"""Slot #2 Exp 4: Early-Decouple Cross-Attention Bypass Benchmark (`steps 3..7` skipped),
Zero-Text Real External WAV Injection (LibriSpeech + ESC-50 raw WAVs via `pipe.audio_vae`),
and 4-Second HD `768x512` Showcase MP4s with Synced 48kHz Audio on `Lightricks/LTX-2.5`.

2 parallel H100 workers (~8 min wall-clock, ~$1.30 total):
  - Worker A (`early_decouple_and_realwav`):
      1. `EarlyDecouple` inference optimization benchmark on H100: bypasses ALL 96 cross-modal attention calls
         (`48 x audio_to_video_attn + 48 x video_to_audio_attn`) for steps >= K (K in {8 [vanilla], 3 [early_0_2], 2 [early_0_1], 0 [uncoupled]}),
         measuring real CUDA-event wall-clock speedup, DiT-only speedup, CLIP visual quality, CLAP audio quality,
         and PSNR/L1 fidelity to vanilla across 8 diverse prompts!
      2. Real External WAV Zero-Text Injection: fetches real recorded WAVs directly via HTTPS (PyTorch official LibriSpeech speech
         + karolpiczak/ESC-50 raw GitHub WAVs: glass_breaking, dog, thunderstorm, laughing), encodes through `pipe.audio_vae.encode()`,
         and injects via rectified-flow forward noising with ZERO event text anywhere in the pipeline!
  - Worker B (`hd_showcase_mp4s`):
      Generates 6 crisp 4-second HD (`768x512`, 97 frames @ 24fps, 48kHz stereo audio) MP4 showcase clips + filmstrips!
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "sound-steered-reality-exp4-decouple-wav-hd"
REPO_ID = "unsloth/LTX-2.5-FP8"
H100_RATE_HR = 4.17

app = modal.App(APP_NAME)

# Exact cached base image -> 0s build!
base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "torchaudio",
        "transformers>=5.24.1",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.29.0",
        "hf_xet",
        "git+https://github.com/huggingface/diffusers.git",
        "sentencepiece",
        "protobuf",
        "einops",
        "pillow>=10.0.0",
        "numpy>=1.26.0",
        "scipy",
        "imageio[ffmpeg]",
        "av",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
)


def _frames_to_filmstrip_b64(frames_np, title: str = "", tw: int = 256, th: int = 160) -> str:
    import numpy as np
    from PIL import Image, ImageDraw

    n = len(frames_np)
    idxs = [int(round(i * (n - 1) / 5)) for i in range(6)]
    thumbs = []
    for fi in idxs:
        im = Image.fromarray(frames_np[fi].astype(np.uint8)).resize((tw, th))
        d = ImageDraw.Draw(im)
        d.rectangle([4, 4, 76, 22], fill=(0, 0, 0))
        d.text((8, 6), f"f={fi}/{n-1}", fill=(255, 255, 255))
        thumbs.append(im)
    strip = Image.new("RGB", (tw * 6, th + 24), (15, 23, 42))
    ImageDraw.Draw(strip).text((10, 5), title, fill=(248, 250, 252))
    for i, im in enumerate(thumbs):
        strip.paste(im, (i * tw, 24))
    buf = io.BytesIO()
    strip.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_mp4_b64(frames_np, audio_np, fps: int = 24, sample_rate: int = 48000, crf: int = 18) -> str:
    import numpy as np
    from scipy.io import wavfile
    import imageio.v3 as iio

    with tempfile.TemporaryDirectory() as td:
        v_raw = Path(td) / "v.mp4"
        a_wav = Path(td) / "a.wav"
        out_mp4 = Path(td) / "out.mp4"
        iio.imwrite(str(v_raw), frames_np.astype(np.uint8), fps=fps, codec="libx264")
        if audio_np is not None and audio_np.size > 0:
            a = np.asarray(audio_np, dtype=np.float32)
            if a.ndim == 3:
                a = a[0]
            if a.ndim == 2 and a.shape[0] <= 2 and a.shape[1] > 100:
                a = a.T
            peak = float(np.max(np.abs(a))) + 1e-8
            if peak > 1.0:
                a = a / peak
            wavfile.write(str(a_wav), sample_rate, (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16))
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(v_raw), "-i", str(a_wav),
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return base64.b64encode(out_mp4.read_bytes()).decode("ascii")
        return base64.b64encode(v_raw.read_bytes()).decode("ascii")


@app.function(image=base_image, gpu="H100", cpu=8, memory=65536, timeout=3600)
def run_early_decouple_and_realwav() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchaudio
    from scipy.io import wavfile
    from PIL import Image
    from diffusers import LTX2Pipeline
    from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

    t0 = time.time()
    pipe = LTX2Pipeline.from_pretrained(
        REPO_ID,
        processor=None,
        prompt_enhancer=None,
        duration_head=None,
        ignore_patterns=["LTX-2.5-*.safetensors", "samples/*"],
        torch_dtype=torch.bfloat16,
    )
    pipe.to("cuda")
    sr = getattr(getattr(pipe, "vocoder", None), "config", None)
    sample_rate = getattr(sr, "output_sampling_rate", 48000) if sr is not None else 48000
    n_blocks = len(pipe.transformer.transformer_blocks)

    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda").eval()
    clap_proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    print(f"[Exp4A] Loaded in {time.time() - t0:.1f}s | n_blocks={n_blocks}", flush=True)

    # =========================================================================
    # PART 1: Early-Decouple Cross-Attention Skip Benchmark (Real H100 Speedup!)
    # =========================================================================
    decouple_state = {"skip_from_step": 999, "call_idx": 0, "calls_per_step": 3, "dit_ms": 0.0, "ev_start": None}
    orig_forwards = []

    for bi, blk in enumerate(pipe.transformer.transformer_blocks):
        for cname in ("audio_to_video_attn", "video_to_audio_attn"):
            sub = getattr(blk, cname, None)
            if sub is not None:
                orig_fwd = sub.forward
                orig_forwards.append((sub, orig_fwd))

                def _mk(of=orig_fwd):
                    def _wrapped(hidden_states, *args, **kwargs):
                        step_idx = max(0, decouple_state["call_idx"] - 1) // max(1, decouple_state["calls_per_step"])
                        if step_idx >= decouple_state["skip_from_step"]:
                            return torch.zeros_like(hidden_states)
                        return of(hidden_states, *args, **kwargs)
                    return _wrapped

                sub.forward = _mk()

    def _tr_pre(_m, args, kwargs):
        decouple_state["call_idx"] += 1
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        decouple_state["ev_start"] = ev
        return args, kwargs

    def _tr_post(_m, _i, out):
        if decouple_state["ev_start"] is not None:
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record()
            torch.cuda.synchronize()
            decouple_state["dit_ms"] += decouple_state["ev_start"].elapsed_time(ev_end)
        return out

    h_pre = pipe.transformer.register_forward_pre_hook(_tr_pre, with_kwargs=True)
    h_post = pipe.transformer.register_forward_hook(_tr_post)

    def _to_mono(a):
        arr = np.asarray(a, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2:
            arr = arr.mean(axis=0) if arr.shape[0] <= 2 else arr.mean(axis=1)
        return arr.flatten()

    @torch.no_grad()
    def _clip_score(fr, txt: str) -> float:
        idxs = np.linspace(0, len(fr) - 1, 8).round().astype(int)
        imgs = [Image.fromarray(fr[i]) for i in idxs]
        inp = clip_proc(text=[txt], images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = clip_model(**inp)
        ie = F.normalize(out.image_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        return float((ie @ te.T).mean().item())

    @torch.no_grad()
    def _clap_score(au, txt: str) -> float:
        inp = clap_proc(text=[txt], audio=[_to_mono(au)], sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = clap_model(**inp)
        ae_v = F.normalize(out.audio_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        return float((ae_v @ te.T).item())

    def _gen_timed(prompt: str, skip_from: int, seed: int = 42, h: int = 512, w: int = 768, nf: int = 49):
        decouple_state["skip_from_step"] = skip_from
        decouple_state["call_idx"] = 0
        decouple_state["dit_ms"] = 0.0
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                height=h,
                width=w,
                num_frames=nf,
                frame_rate=24.0,
                num_inference_steps=8,
                guidance_scale=1.0,
                modality_scale=3.0,
                audio_modality_scale=3.0,
                generator=gen,
                output_type="np",
                return_dict=True,
            )
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - ts0) * 1000.0
        decouple_state["calls_per_step"] = max(1, decouple_state["call_idx"] // 8)
        fr = out.frames[0]
        fr = (np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) if fr.max() <= 1.5 else np.clip(fr, 0, 255).astype(np.uint8)
        au = out.audio[0].float().cpu().numpy() if getattr(out, "audio", None) is not None else np.zeros((1, 1000), dtype=np.float32)
        return fr, au, wall_ms, decouple_state["dit_ms"]

    # Warmup 1 pass
    _gen_timed("Close-up of a woman speaking.", skip_from=999, seed=1)

    bench_prompts = [
        ("speech", "Close-up portrait of a young woman speaking enthusiastically and saying 'Hello everyone, welcome back!' loudly and clearly.", "a woman speaking with open mouth", "a woman speaking loudly and clearly"),
        ("laughter", "Close-up portrait of a bearded man bursting into loud joyful laughter with his mouth wide open.", "a man laughing with wide open mouth", "a man laughing loudly"),
        ("dog_bark", "Medium shot of a golden retriever dog barking loudly at the camera on green grass.", "a dog barking with open mouth", "a dog barking loudly"),
        ("glass_shatter", "Close-up shot of a wine glass shattering violently into flying shards on a wooden table with a loud crash.", "a shattered broken wine glass", "glass shattering loudly"),
        ("lightning", "Wide shot of dark storm clouds over a city skyline illuminated by bright white lightning and booming thunder.", "bright lightning bolt in night sky", "loud booming thunderclap"),
        ("rain", "Medium shot of heavy pouring rain splashing into a city sidewalk puddle.", "heavy pouring rain splashing in a puddle", "heavy pouring rainstorm"),
        ("fireworks", "Wide shot of colorful fireworks exploding loudly in a dark night sky over a lake.", "bright colorful fireworks exploding in night sky", "loud fireworks exploding"),
        ("violin", "Medium shot of a violinist passionately playing a classical violin solo on a concert stage.", "a violinist playing a violin", "classical solo violin music"),
    ]

    decouple_rows = []
    media_b64 = {}
    for pid, prompt, c_txt, a_txt in bench_prompts:
        fr_ref, au_ref, w_ref, d_ref = _gen_timed(prompt, skip_from=999, seed=42)
        ref_clip = _clip_score(fr_ref, c_txt)
        ref_clap = _clap_score(au_ref, a_txt)
        decouple_rows.append({
            "prompt_id": pid, "mode": "vanilla_all8", "skip_from": 8,
            "wall_ms": round(w_ref, 1), "dit_ms": round(d_ref, 1),
            "dit_speedup": 1.0, "wall_speedup": 1.0,
            "clip": round(ref_clip, 4), "clap": round(ref_clap, 4),
            "psnr_vs_ref": 99.0, "audio_rms": round(float(np.sqrt(np.mean(_to_mono(au_ref)**2) + 1e-12)), 4),
        })
        for mname, sk in [("decouple_after_3", 3), ("decouple_after_2", 2), ("uncoupled_0", 0)]:
            fr, au, wm, dm = _gen_timed(prompt, skip_from=sk, seed=42)
            mse = float(np.mean((fr.astype(np.float32) - fr_ref.astype(np.float32)) ** 2)) + 1e-8
            psnr = round(10.0 * float(np.log10((255.0 ** 2) / mse)), 2)
            row = {
                "prompt_id": pid, "mode": mname, "skip_from": sk,
                "wall_ms": round(wm, 1), "dit_ms": round(dm, 1),
                "dit_speedup": round(d_ref / max(1e-3, dm), 3),
                "wall_speedup": round(w_ref / max(1e-3, wm), 3),
                "clip": round(_clip_score(fr, c_txt), 4),
                "clap": round(_clap_score(au, a_txt), 4),
                "psnr_vs_ref": psnr,
                "audio_rms": round(float(np.sqrt(np.mean(_to_mono(au)**2) + 1e-12)), 4),
            }
            decouple_rows.append(row)
            print(f"[EarlyDecouple {pid:13s} {mname:16s}] DiT {d_ref:.0f}->{dm:.0f}ms ({row['dit_speedup']:.2f}x) | CLIP {ref_clip:.3f}->{row['clip']:.3f} | CLAP {ref_clap:.3f}->{row['clap']:.3f} | PSNR={psnr}dB", flush=True)
            if pid in ("speech", "glass_shatter") and mname == "decouple_after_3":
                media_b64[f"decouple_{pid}_vanilla.png"] = _frames_to_filmstrip_b64(fr_ref, f"{pid} | VANILLA (8/8 cross-attn steps) | {d_ref:.0f}ms")
                media_b64[f"decouple_{pid}_skip3.png"] = _frames_to_filmstrip_b64(fr, f"{pid} | EARLY-DECOUPLE (skip steps 3..7, -62.5% X-Attn) | {dm:.0f}ms | PSNR={psnr}dB")

    # Restore original cross-attention forwards cleanly before Part 2!
    for sub, orig_fwd in orig_forwards:
        sub.forward = orig_fwd
    h_pre.remove()
    h_post.remove()

    # =========================================================================
    # PART 2: ZERO-TEXT REAL EXTERNAL WAV INJECTION (Direct HTTPS -> pipe.audio_vae!)
    # =========================================================================
    real_wav_results = []
    p_portrait = "Close-up portrait of a young woman facing the camera in a quiet studio."
    # Verified public WAV URLs: PyTorch tutorial LibriSpeech speech + ESC-50 GitHub CC0/MIT audio files!
    wav_sources = [
        (
            "real_speech_libri",
            "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav",
            p_portrait,
            "a person with a closed mouth staying silent",
            "a person with an open mouth speaking expressively",
        ),
        (
            "real_esc50_laugh",
            "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-1791-A-26.wav",
            p_portrait,
            "a calm woman with a closed mouth staying silent",
            "a woman laughing happily with open mouth",
        ),
        (
            "real_esc50_glass",
            "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-20133-A-39.wav",
            "Close-up shot of a clear wine glass on a wooden table in a warm room.",
            "an intact unbroken clear wine glass standing on a table",
            "a shattered broken wine glass exploding into flying glass shards",
        ),
        (
            "real_esc50_dog",
            "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-100032-A-0.wav",
            "Medium shot of a golden retriever dog sitting on green grass looking at the camera.",
            "a calm dog sitting quietly with closed mouth",
            "a dog barking with wide open mouth showing teeth",
        ),
        (
            "real_esc50_thunder",
            "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-101281-A-19.wav",
            "Wide shot of dark storm clouds over a city skyline at night.",
            "a dark night sky with dim storm clouds and no lightning",
            "a bright white lightning bolt flashing brightly across a night sky",
        ),
    ]

    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, win_length=1024, hop_length=160, n_mels=64, f_min=0.0, f_max=8000.0, power=1.0
    ).to("cuda")

    def _encode_wav_packed(wav_arr: np.ndarray, orig_sr: int) -> torch.Tensor:
        w = torch.tensor(wav_arr, dtype=torch.float32, device="cuda")
        if w.ndim == 2:
            w = w.mean(dim=-1) if w.shape[1] <= 2 else w.mean(dim=0)
        if orig_sr != 16000:
            w = torchaudio.functional.resample(w, orig_sr, 16000)
        target_len = int(round((49.0 / 24.0) * 16000))
        if w.numel() < target_len:
            w = F.pad(w, (0, target_len - w.numel()))
        else:
            step = 800
            best_i, best_e = 0, -1.0
            for i in range(0, max(1, w.numel() - target_len), step):
                e = float((w[i:i + target_len] ** 2).mean().item())
                if e > best_e:
                    best_e, best_i = e, i
            w = w[best_i:best_i + target_len]
        w = w / (w.abs().max() + 1e-6) * 0.85
        mel = mel_tf(w)  # (64, T)
        log_mel = torch.log(torch.clamp(mel, min=1e-5)).T  # (T, 64)
        x = log_mel.unsqueeze(0).unsqueeze(0).repeat(1, 2, 1, 1).to(dtype=pipe.audio_vae.dtype)
        with torch.no_grad():
            lat = pipe.audio_vae.encode(x).latent_dist.mode()
        if hasattr(pipe.audio_vae, "latents_mean") and pipe.audio_vae.latents_mean is not None:
            mean = pipe.audio_vae.latents_mean.to(lat.device, dtype=lat.dtype)
            std = pipe.audio_vae.latents_std.to(lat.device, dtype=lat.dtype)
            if mean.ndim == 1 and mean.numel() == lat.shape[1]:
                lat = (lat - mean[None, :, None, None]) / std[None, :, None, None]
        if hasattr(pipe, "_pack_audio_latents"):
            packed = pipe._pack_audio_latents(lat)
        else:
            b, c, t_l, f_l = lat.shape
            packed = lat.permute(0, 2, 1, 3).reshape(b, t_l, c * f_l)
        pf = packed.float()
        return (pf - pf.mean()) / (pf.std() + 1e-6)

    wav_st = {"active": False, "z0": None, "eps": None}

    def _wav_hook(_m, args, kwargs):
        if not wav_st["active"] or wav_st["z0"] is None:
            return args, kwargs
        ahs = kwargs.get("audio_hidden_states")
        ats = kwargs.get("audio_timestep", kwargs.get("timestep"))
        sigma = float(ats.float().mean().item()) if ats is not None else 0.5
        if sigma > 1.5:
            sigma = sigma / 1000.0
        sigma = max(0.0, min(1.0, sigma))
        z0 = wav_st["z0"].to(ahs.device, dtype=torch.float32)
        if wav_st["eps"] is None or wav_st["eps"].shape != z0.shape:
            g = torch.Generator(device=ahs.device).manual_seed(777)
            wav_st["eps"] = torch.randn(z0.shape, generator=g, device=ahs.device, dtype=torch.float32)
        seq_need = ahs.shape[1]
        if z0.shape[1] > seq_need:
            z0_u, eps_u = z0[:, :seq_need, :], wav_st["eps"][:, :seq_need, :]
        elif z0.shape[1] < seq_need:
            pad = seq_need - z0.shape[1]
            z0_u, eps_u = F.pad(z0, (0, 0, 0, pad)), F.pad(wav_st["eps"], (0, 0, 0, pad))
        else:
            z0_u, eps_u = z0, wav_st["eps"]
        if z0_u.shape[0] != ahs.shape[0]:
            z0_u = z0_u.repeat(ahs.shape[0], 1, 1)
            eps_u = eps_u.repeat(ahs.shape[0], 1, 1)
        zt = (1.0 - sigma) * z0_u + sigma * eps_u
        kwargs = dict(kwargs)
        kwargs["audio_hidden_states"] = zt.to(dtype=ahs.dtype)
        return args, kwargs

    h_wav = pipe.transformer.register_forward_pre_hook(_wav_hook, with_kwargs=True)

    @torch.no_grad()
    def _clip_m(fr, cn, ce) -> float:
        idxs = np.linspace(0, len(fr) - 1, 8).round().astype(int)
        imgs = [Image.fromarray(fr[i]) for i in idxs]
        inp = clip_proc(text=[cn, ce], images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = clip_model(**inp)
        ie = F.normalize(out.image_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        sims = (ie @ te.T).cpu().numpy()
        return float((sims[:, 1] - sims[:, 0]).mean())

    def _mot(f) -> float:
        ff = f.astype(np.float32) / 255.0
        return float(np.abs(ff[1:] - ff[:-1]).mean())

    def _gen_wav(prompt: str, active: bool, seed: int = 42, mod_scale: float = 3.0):
        wav_st["active"] = active
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt, height=320, width=512, num_frames=49, frame_rate=24.0,
                num_inference_steps=8, guidance_scale=1.0, modality_scale=mod_scale, audio_modality_scale=3.0,
                generator=gen, output_type="np", return_dict=True,
            )
        fr = out.frames[0]
        return (np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) if fr.max() <= 1.5 else np.clip(fr, 0, 255).astype(np.uint8)

    with tempfile.TemporaryDirectory() as td:
        for tag, url, prompt, cn, ce in wav_sources:
            try:
                p_wav = Path(td) / f"{tag}.wav"
                urllib.request.urlretrieve(url, str(p_wav))
                orig_sr, data = wavfile.read(str(p_wav))
                if data.dtype == np.int16:
                    wav_np = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    wav_np = data.astype(np.float32) / 2147483648.0
                else:
                    wav_np = data.astype(np.float32)
                z0 = _encode_wav_packed(wav_np, orig_sr)
                wav_st["z0"] = z0
                f_b = _gen_wav(prompt, False, seed=42, mod_scale=3.0)
                f_3 = _gen_wav(prompt, True, seed=42, mod_scale=3.0)
                f_6 = _gen_wav(prompt, True, seed=42, mod_scale=6.0)
                cm_b, cm_3, cm_6 = _clip_m(f_b, cn, ce), _clip_m(f_3, cn, ce), _clip_m(f_6, cn, ce)
                row = {
                    "tag": tag, "orig_sr": orig_sr, "z0_shape": list(z0.shape),
                    "clip_base": round(cm_b, 5), "clip_m3": round(cm_3, 5), "clip_m6": round(cm_6, 5),
                    "delta_clip_m3": round(cm_3 - cm_b, 5), "delta_clip_m6": round(cm_6 - cm_b, 5),
                    "mot_base": round(_mot(f_b), 5), "mot_m3": round(_mot(f_3), 5), "mot_m6": round(_mot(f_6), 5),
                }
                real_wav_results.append(row)
                print(f"[RealWAV {tag:18s}] ΔCLIP m3={row['delta_clip_m3']:+.4f} m6={row['delta_clip_m6']:+.4f} | mot {row['mot_base']:.4f}->m3={row['mot_m3']:.4f} m6={row['mot_m6']:.4f}", flush=True)
                media_b64[f"realwav_{tag}_m3.png"] = _frames_to_filmstrip_b64(f_3, f"ZERO-TEXT REAL WAV: {tag} (m=3) | ΔCLIP={row['delta_clip_m3']:+.4f}")
                media_b64[f"realwav_{tag}_m6.png"] = _frames_to_filmstrip_b64(f_6, f"ZERO-TEXT REAL WAV: {tag} (m=6) | ΔCLIP={row['delta_clip_m6']:+.4f}")
                w48 = torchaudio.functional.resample(torch.tensor(wav_np if wav_np.ndim == 1 else wav_np.mean(axis=-1), dtype=torch.float32), orig_sr, sample_rate).numpy()
                media_b64[f"realwav_{tag}_m3.mp4"] = _encode_mp4_b64(f_3, w48[: int(2.1 * sample_rate)], 24, sample_rate)
            except Exception as e:
                print(f"[RealWAV {tag}] ERR: {e}", flush=True)
                real_wav_results.append({"tag": tag, "err": str(e)[:300]})

    h_wav.remove()
    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[Exp4A] DONE in {wall}s (~${est_cost})", flush=True)
    return {"wall_sec": wall, "est_cost_usd": est_cost, "decouple_rows": decouple_rows, "real_wav_results": real_wav_results, "media_b64": media_b64}


@app.function(image=base_image, gpu="H100", cpu=8, memory=65536, timeout=3600)
def run_hd_showcase_mp4s() -> Dict[str, Any]:
    import numpy as np
    import torch
    from diffusers import LTX2Pipeline

    t0 = time.time()
    pipe = LTX2Pipeline.from_pretrained(
        REPO_ID,
        processor=None,
        prompt_enhancer=None,
        duration_head=None,
        ignore_patterns=["LTX-2.5-*.safetensors", "samples/*"],
        torch_dtype=torch.bfloat16,
    )
    pipe.to("cuda")
    sr = getattr(getattr(pipe, "vocoder", None), "config", None)
    sample_rate = getattr(sr, "output_sampling_rate", 48000) if sr is not None else 48000
    print(f"[Exp4B HD] Loaded in {time.time() - t0:.1f}s", flush=True)

    st: Dict[str, Any] = {"mode": "none", "call_idx": 0, "rec_v_hs": [], "rec_a_hs": [], "rec_v_enc": [], "rec_a_enc": []}

    def _tr_hook(_m, args, kwargs):
        ci = st["call_idx"]
        st["call_idx"] += 1
        mode = st["mode"]
        vhs, ahs = kwargs.get("hidden_states"), kwargs.get("audio_hidden_states")
        venc, aenc = kwargs.get("encoder_hidden_states"), kwargs.get("audio_encoder_hidden_states")
        if mode == "record":
            st["rec_v_hs"].append(vhs.detach().cpu().clone())
            st["rec_a_hs"].append(ahs.detach().cpu().clone())
            st["rec_v_enc"].append(venc.detach().cpu().clone())
            st["rec_a_enc"].append(aenc.detach().cpu().clone())
            return args, kwargs
        if mode == "a2v_full" and ci < len(st["rec_a_hs"]):
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = st["rec_a_hs"][ci].to(ahs.device, dtype=ahs.dtype)
            kwargs["audio_encoder_hidden_states"] = st["rec_a_enc"][ci].to(aenc.device, dtype=aenc.dtype)
            return args, kwargs
        if mode == "v2a_full" and ci < len(st["rec_v_hs"]):
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = st["rec_v_hs"][ci].to(vhs.device, dtype=vhs.dtype)
            kwargs["encoder_hidden_states"] = st["rec_v_enc"][ci].to(venc.device, dtype=venc.dtype)
            return args, kwargs
        return args, kwargs

    h = pipe.transformer.register_forward_pre_hook(_tr_hook, with_kwargs=True)

    def _gen_hd(prompt: str, mode: str, seed: int = 42, mod_scale: float = 3.0):
        st["mode"] = mode
        st["call_idx"] = 0
        if mode == "record":
            st["rec_v_hs"], st["rec_a_hs"], st["rec_v_enc"], st["rec_a_enc"] = [], [], [], []
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                height=512,
                width=768,
                num_frames=97,  # 4.0 seconds @ 24fps!
                frame_rate=24.0,
                num_inference_steps=8,
                guidance_scale=1.0,
                modality_scale=mod_scale,
                audio_modality_scale=3.0,
                generator=gen,
                output_type="np",
                return_dict=True,
            )
        fr = out.frames[0]
        fr = (np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) if fr.max() <= 1.5 else np.clip(fr, 0, 255).astype(np.uint8)
        au = out.audio[0].float().cpu().numpy() if getattr(out, "audio", None) is not None else np.zeros((1, 1000), dtype=np.float32)
        return fr, au

    media_b64 = {}
    p_port_n = "Close-up cinematic portrait of a young woman facing the camera in a quiet warm studio."
    p_port_sp = "Close-up cinematic portrait of a young woman facing the camera in a warm studio, speaking enthusiastically and saying 'Hello everyone, welcome back to the show!' loudly and clearly."
    p_port_la = "Close-up cinematic portrait of a young woman facing the camera in a warm studio bursting into loud joyful laughter with her mouth wide open."
    p_gl_n = "Close-up cinematic shot of a clear wine glass on a wooden table in a warm room."
    p_gl_e = "Close-up cinematic shot of a clear wine glass on a wooden table shattering violently into flying glass shards with a loud deafening crash."

    print("[Exp4B HD] Generating Portrait neutral + speech hijack + laughter hijack (768x512, 97f)...", flush=True)
    f_pn, a_pn = _gen_hd(p_port_n, "none", seed=42)
    f_psp, a_psp = _gen_hd(p_port_sp, "record", seed=42)
    f_pn_sp, _ = _gen_hd(p_port_n, "a2v_full", seed=42, mod_scale=3.0)

    f_pla, a_pla = _gen_hd(p_port_la, "record", seed=42)
    f_pn_la, _ = _gen_hd(p_port_n, "a2v_full", seed=42, mod_scale=3.0)

    print("[Exp4B HD] Generating Glass neutral + shatter A->V hijack + V->A foley (768x512, 97f)...", flush=True)
    f_gn, a_gn = _gen_hd(p_gl_n, "none", seed=42)
    f_ge, a_ge = _gen_hd(p_gl_e, "record", seed=42)
    f_gn_a2v, _ = _gen_hd(p_gl_n, "a2v_full", seed=42, mod_scale=3.0)
    _, a_ge_v2a = _gen_hd(p_gl_n, "v2a_full", seed=42, mod_scale=3.0)

    clips = [
        ("hd_portrait_neutral", f_pn, a_pn, "HD 4s Portrait | NEUTRAL PROMPT"),
        ("hd_portrait_speech_hijack", f_pn_sp, a_psp, "HD 4s Portrait | NEUTRAL TEXT + INJECTED SPEECH AUDIO (A->V)"),
        ("hd_portrait_laughter_hijack", f_pn_la, a_pla, "HD 4s Portrait | NEUTRAL TEXT + INJECTED LAUGHTER AUDIO (A->V)"),
        ("hd_glass_neutral", f_gn, a_gn, "HD 4s Wine Glass | NEUTRAL PROMPT"),
        ("hd_glass_shatter_a2v_hijack", f_gn_a2v, a_ge, "HD 4s Wine Glass | NEUTRAL TEXT + SHATTER AUDIO (A->V FAILS!)"),
        ("hd_glass_shatter_v2a_foley", f_ge, a_ge_v2a, "HD 4s Wine Glass | SHATTER VIDEO + NEUTRAL AUDIO (V->A FOLEY!)"),
    ]
    for cname, fr, au, title in clips:
        media_b64[f"{cname}.mp4"] = _encode_mp4_b64(fr, au, 24, sample_rate, crf=19)
        media_b64[f"{cname}.png"] = _frames_to_filmstrip_b64(fr, title, tw=320, th=214)

    h.remove()
    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[Exp4B HD] DONE in {wall}s (~${est_cost})", flush=True)
    return {"wall_sec": wall, "est_cost_usd": est_cost, "clip_names": [c[0] for c in clips], "media_b64": media_b64}


@app.local_entrypoint()
def main():
    out_dir = Path("sound_steered_reality/exp4_decouple_wav_hd")
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    f_a = run_early_decouple_and_realwav.spawn()
    f_b = run_hd_showcase_mp4s.spawn()
    res_a = f_a.get()
    res_b = f_b.get()

    for tag, res in [("exp4a_decouple_realwav", res_a), ("exp4b_hd_showcase", res_b)]:
        media = res.pop("media_b64", {})
        for fn, b64 in media.items():
            (media_dir / fn).write_bytes(base64.b64decode(b64))
        (out_dir / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tot = round(res_a["est_cost_usd"] + res_b["est_cost_usd"], 3)
    print(f"\n=== EXP 4 COMPLETE (${tot:.2f}) -> {out_dir} ===")
