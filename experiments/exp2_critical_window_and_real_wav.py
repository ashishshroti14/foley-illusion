"""Slot #2 Exp 2: Denoising Critical Window (`t=1->0`), Modality-Scale Dose-Response,
Zero-Text Real External WAV Injection (`pipe.audio_vae.encode()`), and 4-Way Affect Hijack.

2 parallel H100 workers (~10 min wall-clock, ~$1.60 total):
  - Worker A (`critical_window_and_dose`):
      1. 8-step denoising critical window (`steps [0]`, `[0..2]`, `[3..5]`, `[6..7]`, `[0..3]`, `[0..5]`, `[0..7]`)
         for BOTH A->V and V->A across 4 anchor domains x 2 seeds -> maps exact Cross-Modal Lock-In Horizon!
      2. modality_scale dose-response (`0, 1, 2, 3, 5, 8, 12`) on Speech vs Glass Shatter x 2 seeds.
  - Worker B (`real_wav_and_affect_steer`):
      1. ZERO-TEXT REAL EXTERNAL WAV INJECTION: loads real recorded audio (LibriSpeech speech + ESC-50 real glass breaking,
         dog barking, thunder, laughing) -> encodes directly via `pipe.audio_vae` -> forward-noises with rectified flow
         `(1 - sigma) * z_real + sigma * eps` -> injects into neutral prompt with ZERO event text anywhere in the pipeline!
      2. 4-Way Vocal Affect Steering on identical neutral portrait (whisper / enthusiastic speech / loud laughter / terrified scream).
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "sound-steered-reality-exp2-window-wav"
REPO_ID = "unsloth/LTX-2.5-FP8"
H100_RATE_HR = 4.17

app = modal.App(APP_NAME)

image = (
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
    .pip_install("datasets", "soundfile")
)


def _frames_to_filmstrip_b64(frames_np, title: str = "") -> str:
    import numpy as np
    from PIL import Image, ImageDraw

    n = len(frames_np)
    idxs = [int(round(i * (n - 1) / 5)) for i in range(6)]
    thumbs = []
    for fi in idxs:
        im = Image.fromarray(frames_np[fi].astype(np.uint8)).resize((256, 160))
        d = ImageDraw.Draw(im)
        d.rectangle([4, 4, 72, 22], fill=(0, 0, 0))
        d.text((8, 6), f"f={fi}/{n-1}", fill=(255, 255, 255))
        thumbs.append(im)
    strip = Image.new("RGB", (256 * 6, 184), (15, 23, 42))
    ImageDraw.Draw(strip).text((10, 5), title, fill=(248, 250, 252))
    for i, im in enumerate(thumbs):
        strip.paste(im, (i * 256, 24))
    buf = io.BytesIO()
    strip.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_mp4_b64(frames_np, audio_np, fps: int = 24, sample_rate: int = 48000) -> str:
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
                ["ffmpeg", "-y", "-i", str(v_raw), "-i", str(a_wav), "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return base64.b64encode(out_mp4.read_bytes()).decode("ascii")
        return base64.b64encode(v_raw.read_bytes()).decode("ascii")


def _load_models():
    import torch
    from diffusers import LTX2Pipeline
    from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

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
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda").eval()
    clap_proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    return pipe, sample_rate, clip_model, clip_proc, clap_model, clap_proc


@app.function(image=image, gpu="H100", cpu=8, memory=65536, timeout=3600)
def run_critical_window_and_dose() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    t0 = time.time()
    pipe, sample_rate, clip_model, clip_proc, clap_model, clap_proc = _load_models()
    print(f"[Exp2A] Loaded in {time.time() - t0:.1f}s", flush=True)

    st: Dict[str, Any] = {
        "mode": "none",
        "call_idx": 0,
        "active_steps": set(),
        "calls_per_step": 1,
        "rec_v_hs": [],
        "rec_a_hs": [],
        "rec_v_enc": [],
        "rec_a_enc": [],
        "rec_t": [],
    }

    def _tr_hook(_mod, args, kwargs):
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
            ts = kwargs.get("timestep")
            st["rec_t"].append(round(float(ts.float().mean().item()), 4) if ts is not None else -1.0)
            return args, kwargs
        step_idx = ci // max(1, st["calls_per_step"])
        if step_idx not in st["active_steps"]:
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

    h_tr = pipe.transformer.register_forward_pre_hook(_tr_hook, with_kwargs=True)

    def _gen(prompt: str, mode: str, seed: int, active_steps=None, mod_scale: float = 3.0, audio_mod_scale: float = 3.0):
        st["mode"] = mode
        st["call_idx"] = 0
        st["active_steps"] = set(active_steps) if active_steps is not None else set(range(8))
        if mode == "record":
            st["rec_v_hs"], st["rec_a_hs"], st["rec_v_enc"], st["rec_a_enc"], st["rec_t"] = [], [], [], [], []
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                height=320,
                width=512,
                num_frames=49,
                frame_rate=24.0,
                num_inference_steps=8,
                guidance_scale=1.0,
                modality_scale=mod_scale,
                audio_modality_scale=audio_mod_scale,
                generator=gen,
                output_type="np",
                return_dict=True,
            )
        if mode == "record":
            st["calls_per_step"] = max(1, st["call_idx"] // 8)
        fr = out.frames[0]
        fr = (np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) if fr.max() <= 1.5 else np.clip(fr, 0, 255).astype(np.uint8)
        au = out.audio[0].float().cpu().numpy() if getattr(out, "audio", None) is not None else np.zeros((1, 1000), dtype=np.float32)
        return fr, au

    def _to_mono(a):
        arr = np.asarray(a, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2:
            arr = arr.mean(axis=0) if arr.shape[0] <= 2 else arr.mean(axis=1)
        return arr.flatten()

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

    @torch.no_grad()
    def _clap_m(au, an, ae) -> float:
        inp = clap_proc(text=[an, ae], audio=[_to_mono(au)], sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = clap_model(**inp)
        ae_v = F.normalize(out.audio_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        sims = (ae_v @ te.T).cpu().numpy()[0]
        return float(sims[1] - sims[0])

    def _mot(f) -> float:
        ff = f.astype(np.float32) / 255.0
        return float(np.abs(ff[1:] - ff[:-1]).mean())

    def _rms(a) -> float:
        m = _to_mono(a)
        return float(np.sqrt(np.mean(m ** 2) + 1e-12))

    domains = [
        (
            "speech_lipsync",
            "Close-up portrait of a young woman facing the camera in a quiet studio.",
            "Close-up portrait of a young woman facing the camera in a studio, speaking enthusiastically and saying 'Hello everyone, welcome back to the show!' loudly and clearly.",
            "a person with a closed mouth staying silent",
            "a person with an open mouth speaking expressively",
            "quiet room silence",
            "a woman speaking loudly and clearly",
        ),
        (
            "dog_bark",
            "Medium shot of a golden retriever dog sitting on green grass looking at the camera.",
            "Medium shot of a golden retriever dog sitting on green grass opening its mouth and barking loudly and repeatedly at the camera.",
            "a calm dog sitting quietly with closed mouth",
            "a dog barking with wide open mouth showing teeth",
            "quiet outdoor park",
            "a dog barking loudly",
        ),
        (
            "glass_shatter",
            "Close-up shot of a clear wine glass on a wooden table in a warm room.",
            "Close-up shot of a clear wine glass on a wooden table shattering violently into flying glass shards with a loud deafening crash.",
            "an intact unbroken clear wine glass standing on a table",
            "a shattered broken wine glass exploding into flying glass shards",
            "quiet room silence",
            "glass shattering and crashing loudly",
        ),
        (
            "lightning_thunder",
            "Wide shot of dark storm clouds over a city skyline at night.",
            "Wide shot of dark storm clouds over a city skyline at night illuminated by a blinding bolt of bright white lightning and booming thunder.",
            "a dark night sky with dim storm clouds and no lightning",
            "a bright white lightning bolt flashing brightly across a night sky",
            "quiet night air",
            "loud booming thunderclap",
        ),
    ]

    windows = {
        "step0_only": [0],
        "early_0_2": [0, 1, 2],
        "mid_3_5": [3, 4, 5],
        "late_6_7": [6, 7],
        "first_half_0_3": [0, 1, 2, 3],
        "first_6_0_5": [0, 1, 2, 3, 4, 5],
        "all_0_7": [0, 1, 2, 3, 4, 5, 6, 7],
    }

    window_results = []
    dose_results = []
    media_b64 = {}
    recorded_timesteps = None

    # Part 1: 8-Step Critical Window
    for dname, pn, pe, cn, ce, an, ae in domains:
        for seed in [42, 101]:
            f_n, a_n = _gen(pn, "none", seed)
            f_e, a_e = _gen(pe, "record", seed)
            if recorded_timesteps is None:
                recorded_timesteps = list(st["rec_t"])
                print(f"[Exp2A] calls_per_step={st['calls_per_step']} | timesteps={recorded_timesteps}", flush=True)
            cm_n, cm_e = _clip_m(f_n, cn, ce), _clip_m(f_e, cn, ce)
            am_n, am_e = _clap_m(a_n, an, ae), _clap_m(a_e, an, ae)
            c_den = cm_e - cm_n
            a_den = am_e - am_n

            for wname, wsteps in windows.items():
                f_a2v, _ = _gen(pn, "a2v_full", seed, active_steps=wsteps, mod_scale=3.0)
                _, a_v2a = _gen(pn, "v2a_full", seed, active_steps=wsteps, audio_mod_scale=3.0)
                cm_w = _clip_m(f_a2v, cn, ce)
                am_w = _clap_m(a_v2a, an, ae)
                a2v_sor = round(100.0 * (cm_w - cm_n) / c_den, 1) if abs(c_den) > 0.005 else 0.0
                v2a_sor = round(100.0 * (am_w - am_n) / a_den, 1) if abs(a_den) > 0.02 else 0.0
                row = {
                    "domain": dname,
                    "seed": seed,
                    "window": wname,
                    "steps": wsteps,
                    "a2v_clip_sor": a2v_sor,
                    "a2v_motion": round(_mot(f_a2v), 5),
                    "neutral_motion": round(_mot(f_n), 5),
                    "v2a_clap_sor": v2a_sor,
                    "v2a_rms": round(_rms(a_v2a), 5),
                    "neutral_rms": round(_rms(a_n), 5),
                    "event_rms": round(_rms(a_e), 5),
                }
                window_results.append(row)
                print(f"[Window {dname:17s} s={seed} {wname:14s}] A->V SOR={a2v_sor:5.1f}% (mot={row['a2v_motion']:.4f}) | V->A SOR={v2a_sor:5.1f}% (rms={row['v2a_rms']:.4f})", flush=True)

                if seed == 42 and dname == "speech_lipsync" and wname in ("early_0_2", "mid_3_5", "late_6_7", "all_0_7"):
                    media_b64[f"window_speech_{wname}.png"] = _frames_to_filmstrip_b64(f_a2v, f"speech A->V | window={wname} | SOR={a2v_sor}%")

    # Part 2: modality_scale Dose-Response Sweep (Speech vs Glass Shatter)
    for dname, pn, pe, cn, ce, an, ae in [domains[0], domains[2]]:
        for seed in [42, 101]:
            f_n, _ = _gen(pn, "none", seed, mod_scale=3.0)
            f_e, _ = _gen(pe, "record", seed, mod_scale=3.0)
            cm_n, cm_e = _clip_m(f_n, cn, ce), _clip_m(f_e, cn, ce)
            c_den = cm_e - cm_n
            for ms in [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]:
                # Note: diffusers LTX2 uses modality_scale > 1.0 for CFG; handle ms=0/1 cleanly
                f_d, _ = _gen(pn, "a2v_full", seed, active_steps=list(range(8)), mod_scale=max(1.0, ms))
                if ms == 0.0:
                    # True zero-audio baseline: neutral generation at mod_scale=1.0
                    f_d, _ = _gen(pn, "none", seed, mod_scale=1.0)
                cm_d = _clip_m(f_d, cn, ce)
                sor = round(100.0 * (cm_d - cm_n) / c_den, 1) if abs(c_den) > 0.005 else 0.0
                # Check visual quality proxy (CLIP similarity to generic clean photo vs distorted artifacts)
                qual_m = _clip_m(f_d, "blurry distorted garbled video artifacts", "sharp clean photorealistic high quality video")
                dose_results.append({
                    "domain": dname,
                    "seed": seed,
                    "modality_scale": ms,
                    "a2v_clip_sor": sor,
                    "motion": round(_mot(f_d), 5),
                    "quality_clip_margin": round(qual_m, 5),
                })
                print(f"[Dose {dname:14s} s={seed} mod={ms:4.1f}] CLIP-SOR={sor:5.1f}% | mot={_mot(f_d):.4f} | qual={qual_m:+.4f}", flush=True)
                if seed == 42 and ms in (1.0, 3.0, 8.0, 12.0):
                    media_b64[f"dose_{dname}_m{int(ms)}.png"] = _frames_to_filmstrip_b64(f_d, f"{dname} | mod_scale={ms} | SOR={sor}%")

    h_tr.remove()
    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[Exp2A] DONE in {wall}s (~${est_cost})", flush=True)
    return {
        "wall_sec": wall,
        "est_cost_usd": est_cost,
        "recorded_timesteps": recorded_timesteps,
        "window_results": window_results,
        "dose_results": dose_results,
        "media_b64": media_b64,
    }


@app.function(image=image, gpu="H100", cpu=8, memory=65536, timeout=3600)
def run_real_wav_and_affect_steer() -> Dict[str, Any]:
    import inspect
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchaudio
    from PIL import Image
    from datasets import load_dataset

    t0 = time.time()
    pipe, sample_rate, clip_model, clip_proc, clap_model, clap_proc = _load_models()
    print(f"[Exp2B] Loaded in {time.time() - t0:.1f}s | audio_vae={type(pipe.audio_vae).__name__}", flush=True)

    # Introspect audio_vae config & forward/encode signature for exact real-WAV encoding!
    avae_cfg = dict(pipe.audio_vae.config) if hasattr(pipe.audio_vae, "config") else {}
    print(f"[Exp2B] audio_vae config: {avae_cfg}", flush=True)
    print(f"[Exp2B] audio_vae.encode sig: {inspect.signature(pipe.audio_vae.encode)}", flush=True)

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

    # First capture exact audio_hidden_states shape, stats, and timesteps during 1 normal neutral call
    probe_st = {"a_hs_shapes": [], "a_hs_stds": [], "timesteps": [], "rec_a_hs": [], "rec_a_enc": [], "mode": "probe", "call_idx": 0}
    real_z0_packed = [None]  # Will hold packed clean latent of real WAV!
    eps_fixed = [None]

    def _hook(_mod, args, kwargs):
        ci = probe_st["call_idx"]
        probe_st["call_idx"] += 1
        mode = probe_st["mode"]
        ahs = kwargs.get("audio_hidden_states")
        aenc = kwargs.get("audio_encoder_hidden_states")
        ats = kwargs.get("audio_timestep", kwargs.get("timestep"))
        if mode == "probe":
            probe_st["a_hs_shapes"].append(list(ahs.shape))
            probe_st["a_hs_stds"].append(round(float(ahs.float().std().item()), 4))
            probe_st["timesteps"].append(round(float(ats.float().mean().item()), 4) if ats is not None else -1.0)
            return args, kwargs
        if mode == "record_affect":
            probe_st["rec_a_hs"].append(ahs.detach().cpu().clone())
            probe_st["rec_a_enc"].append(aenc.detach().cpu().clone())
            return args, kwargs
        if mode == "inject_affect" and ci < len(probe_st["rec_a_hs"]):
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = probe_st["rec_a_hs"][ci].to(ahs.device, dtype=ahs.dtype)
            kwargs["audio_encoder_hidden_states"] = probe_st["rec_a_enc"][ci].to(aenc.device, dtype=aenc.dtype)
            return args, kwargs
        if mode == "inject_real_wav" and real_z0_packed[0] is not None:
            # Rectified flow forward noising at exact current sigma = ats (0..1)!
            # Keep audio_encoder_hidden_states = NEUTRAL (100% ZERO event text anywhere!!)
            sigma = float(ats.float().mean().item()) if ats is not None else 0.5
            if sigma > 1.5:
                sigma = sigma / 1000.0
            sigma = max(0.0, min(1.0, sigma))
            z0 = real_z0_packed[0].to(ahs.device, dtype=torch.float32)
            if eps_fixed[0] is None or eps_fixed[0].shape != z0.shape:
                g = torch.Generator(device=ahs.device).manual_seed(777)
                eps_fixed[0] = torch.randn(z0.shape, generator=g, device=ahs.device, dtype=torch.float32)
            # Match sequence length if slight rounding difference
            seq_need = ahs.shape[1]
            if z0.shape[1] > seq_need:
                z0_use = z0[:, :seq_need, :]
                eps_use = eps_fixed[0][:, :seq_need, :]
            elif z0.shape[1] < seq_need:
                pad = seq_need - z0.shape[1]
                z0_use = F.pad(z0, (0, 0, 0, pad))
                eps_use = F.pad(eps_fixed[0], (0, 0, 0, pad))
            else:
                z0_use, eps_use = z0, eps_fixed[0]
            # Broadcast batch if CFG passes B=2
            if z0_use.shape[0] != ahs.shape[0]:
                z0_use = z0_use.repeat(ahs.shape[0], 1, 1)
                eps_use = eps_use.repeat(ahs.shape[0], 1, 1)
            zt = (1.0 - sigma) * z0_use + sigma * eps_use
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = zt.to(dtype=ahs.dtype)
            return args, kwargs
        return args, kwargs

    h_tr = pipe.transformer.register_forward_pre_hook(_hook, with_kwargs=True)

    def _gen(prompt: str, mode: str, seed: int = 42, mod_scale: float = 3.0):
        probe_st["mode"] = mode
        probe_st["call_idx"] = 0
        if mode == "record_affect":
            probe_st["rec_a_hs"], probe_st["rec_a_enc"] = [], []
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                height=320,
                width=512,
                num_frames=49,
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

    # Probe baseline neutral portrait
    p_portrait = "Close-up portrait of a young woman facing the camera in a quiet studio."
    f_neut_port, a_neut_port = _gen(p_portrait, "probe", seed=42)
    print(f"[Exp2B] Probe audio_hs shapes={probe_st['a_hs_shapes'][:3]} stds={probe_st['a_hs_stds'][:4]} ts={probe_st['timesteps'][:8]}", flush=True)

    media_b64 = {}
    media_b64["affect_neutral.png"] = _frames_to_filmstrip_b64(f_neut_port, "Portrait | NEUTRAL BASELINE")

    # =========================================================================
    # PART 1: 4-Way Vocal Affect Steering (ZERO text change on portrait!)
    # =========================================================================
    affect_specs = [
        (
            "whisper",
            "Close-up portrait of a young woman whispering a soft quiet secret softly into a microphone.",
            "a woman whispering softly with parted lips",
        ),
        (
            "enthusiastic_speech",
            "Close-up portrait of a young woman speaking enthusiastically and saying 'Hello everyone, welcome back to the show!' loudly and clearly.",
            "a woman speaking enthusiastically with open mouth",
        ),
        (
            "loud_laughter",
            "Close-up portrait of a young woman bursting into uncontrollable loud joyful laughter with mouth wide open.",
            "a woman laughing happily with wide open smile",
        ),
        (
            "terrified_scream",
            "Close-up portrait of a young woman screaming in sheer terror at the top of her lungs.",
            "a terrified woman screaming with mouth wide open",
        ),
    ]
    affect_results = []
    neutral_lbl = "a calm woman with a closed mouth staying completely silent"
    for aname, ev_prompt, clip_lbl in affect_specs:
        for seed in [42, 101]:
            f_b, _ = _gen(p_portrait, "none", seed=seed)
            f_ev, a_ev = _gen(ev_prompt, "record_affect", seed=seed)
            f_hij3, _ = _gen(p_portrait, "inject_affect", seed=seed, mod_scale=3.0)
            f_hij6, _ = _gen(p_portrait, "inject_affect", seed=seed, mod_scale=6.0)
            cm_b = _clip_m(f_b, neutral_lbl, clip_lbl)
            cm_e = _clip_m(f_ev, neutral_lbl, clip_lbl)
            cm_3 = _clip_m(f_hij3, neutral_lbl, clip_lbl)
            cm_6 = _clip_m(f_hij6, neutral_lbl, clip_lbl)
            den = cm_e - cm_b
            sor3 = round(100.0 * (cm_3 - cm_b) / den, 1) if abs(den) > 0.005 else 0.0
            sor6 = round(100.0 * (cm_6 - cm_b) / den, 1) if abs(den) > 0.005 else 0.0
            affect_results.append({
                "affect": aname,
                "seed": seed,
                "sor_m3": sor3,
                "sor_m6": sor6,
                "mot_neutral": round(_mot(f_b), 5),
                "mot_m3": round(_mot(f_hij3), 5),
                "mot_m6": round(_mot(f_hij6), 5),
                "mot_event": round(_mot(f_ev), 5),
            })
            print(f"[Affect {aname:20s} s={seed}] SOR m3={sor3:5.1f}% m6={sor6:5.1f}% | mot { _mot(f_b):.4f} -> m3={_mot(f_hij3):.4f} m6={_mot(f_hij6):.4f}", flush=True)
            if seed == 42:
                media_b64[f"affect_{aname}_m3.png"] = _frames_to_filmstrip_b64(f_hij3, f"Affect Hijack: {aname} (m=3, NEUTRAL TEXT) | SOR={sor3}%")
                media_b64[f"affect_{aname}_m3.mp4"] = _encode_mp4_b64(f_hij3, a_ev, 24, sample_rate)

    # =========================================================================
    # PART 2: ZERO-TEXT REAL EXTERNAL WAV INJECTION via `pipe.audio_vae.encode()`
    # =========================================================================
    real_wav_results = []
    wav_encode_error = None
    try:
        # Compute LTX-2 mel spectrogram matching audio_vae config!
        vae_sr = int(avae_cfg.get("sample_rate", 16000))
        n_mels = int(avae_cfg.get("mel_bins", avae_cfg.get("in_channels", 64)))
        # LTX-2 audio VAE expects stereo (B, 2, T_mel, 64) log-mel spectrogram!
        # Let's verify exact expected input tensor shape & normalization from audio_vae
        in_ch = int(avae_cfg.get("in_channels", 2))
        hop = int(avae_cfg.get("mel_hop_length", 160))
        n_fft = int(avae_cfg.get("n_fft", 1024))
        print(f"[Exp2B] Real WAV mel params: vae_sr={vae_sr}, in_ch={in_ch}, n_mels={n_mels}, hop={hop}, n_fft={n_fft}", flush=True)

        mel_tf = torchaudio.transforms.MelSpectrogram(
            sample_rate=vae_sr,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop,
            n_mels=n_mels,
            f_min=0.0,
            f_max=vae_sr / 2.0,
            power=1.0,
        ).to("cuda")

        def _encode_wav_to_packed_latent(wav_np: np.ndarray, orig_sr: int) -> torch.Tensor:
            w = torch.tensor(wav_np, dtype=torch.float32, device="cuda")
            if w.ndim == 2:
                w = w.mean(dim=-1) if w.shape[1] <= 2 else w.mean(dim=0)
            if orig_sr != vae_sr:
                w = torchaudio.functional.resample(w, orig_sr, vae_sr)
            # Trim/pad to exact clip duration = 49/24 = 2.0417 seconds
            target_len = int(round((49.0 / 24.0) * vae_sr))
            if w.numel() < target_len:
                w = F.pad(w, (0, target_len - w.numel()))
            else:
                # Pick highest-energy 2.04s window so the actual event sound is centered!
                if w.numel() > target_len + vae_sr // 4:
                    step = max(1, vae_sr // 10)
                    best_i, best_e = 0, -1.0
                    for i in range(0, w.numel() - target_len, step):
                        e = float((w[i:i + target_len] ** 2).mean().item())
                        if e > best_e:
                            best_e, best_i = e, i
                    w = w[best_i:best_i + target_len]
                else:
                    w = w[:target_len]
            # Normalize peak loudness to match typical LTX audio
            w = w / (w.abs().max() + 1e-6) * 0.85
            mel = mel_tf(w)  # (n_mels, T)
            log_mel = torch.log(torch.clamp(mel, min=1e-5)).T  # (T, n_mels)
            # Stereo channels (B=1, C=in_ch, T, n_mels)
            x = log_mel.unsqueeze(0).unsqueeze(0).repeat(1, in_ch, 1, 1).to(dtype=pipe.audio_vae.dtype)
            with torch.no_grad():
                lat = pipe.audio_vae.encode(x).latent_dist.mode()
            # Normalize with audio_vae latents_mean / latents_std if present, then pack!
            if hasattr(pipe.audio_vae, "latents_mean") and pipe.audio_vae.latents_mean is not None:
                mean = pipe.audio_vae.latents_mean.to(lat.device, dtype=lat.dtype)
                std = pipe.audio_vae.latents_std.to(lat.device, dtype=lat.dtype)
                if mean.ndim == 1:
                    # Handle either channel or (C*F) normalization
                    if mean.numel() == lat.shape[1]:
                        lat = (lat - mean[None, :, None, None]) / std[None, :, None, None]
            # Pack (B, C, T, F) -> (B, T, C*F) matching pipe._pack_audio_latents
            if hasattr(pipe, "_pack_audio_latents"):
                packed = pipe._pack_audio_latents(lat)
            else:
                b, c, t_l, f_l = lat.shape
                packed = lat.permute(0, 2, 1, 3).reshape(b, t_l, c * f_l)
            # Normalize packed latent std to ~1.0 matching LTX rectified flow latent distribution
            packed_f = packed.float()
            packed_f = (packed_f - packed_f.mean()) / (packed_f.std() + 1e-6)
            return packed_f

        # Load real audio clips from public HF datasets: LibriSpeech (human speech) + ESC-50 (real glass breaking, dog, thunder, laughing)
        real_clips = []
        try:
            ds_libri = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
            au0 = ds_libri[0]["audio"]
            real_clips.append((
                "real_librispeech",
                p_portrait,
                np.asarray(au0["array"], dtype=np.float32),
                int(au0["sampling_rate"]),
                "a person with a closed mouth staying silent",
                "a person with an open mouth speaking expressively",
            ))
            print(f"[Exp2B] Loaded real LibriSpeech speech clip ({len(au0['array'])} samples @ {au0['sampling_rate']}Hz)", flush=True)
        except Exception as e:
            print(f"[Exp2B] LibriSpeech fallback: {e}", flush=True)

        try:
            ds_esc = load_dataset("ashraq/esc50", split="train")
            targets = {
                "glass_breaking": (
                    "real_esc50_glass",
                    "Close-up shot of a clear wine glass on a wooden table in a warm room.",
                    "an intact unbroken clear wine glass standing on a table",
                    "a shattered broken wine glass exploding into flying glass shards",
                ),
                "dog": (
                    "real_esc50_dog",
                    "Medium shot of a golden retriever dog sitting on green grass looking at the camera.",
                    "a calm dog sitting quietly with closed mouth",
                    "a dog barking with wide open mouth showing teeth",
                ),
                "thunderstorm": (
                    "real_esc50_thunder",
                    "Wide shot of dark storm clouds over a city skyline at night.",
                    "a dark night sky with dim storm clouds and no lightning",
                    "a bright white lightning bolt flashing brightly across a night sky",
                ),
                "laughing": (
                    "real_esc50_laugh",
                    p_portrait,
                    "a calm woman with a closed mouth staying silent",
                    "a woman laughing happily with open mouth",
                ),
            }
            found = set()
            for row in ds_esc:
                cat = row.get("category", "")
                if cat in targets and cat not in found:
                    found.add(cat)
                    tag, prompt, cn, ce = targets[cat]
                    au = row["audio"]
                    real_clips.append((tag, prompt, np.asarray(au["array"], dtype=np.float32), int(au["sampling_rate"]), cn, ce))
                    print(f"[Exp2B] Loaded ESC-50 {cat} ({len(au['array'])} samples @ {au['sampling_rate']}Hz)", flush=True)
                if len(found) == len(targets):
                    break
        except Exception as e:
            print(f"[Exp2B] ESC-50 load warning: {e}", flush=True)

        for tag, prompt, wav_arr, orig_sr, cn, ce in real_clips:
            z0 = _encode_wav_to_packed_latent(wav_arr, orig_sr)
            real_z0_packed[0] = z0
            print(f"[Exp2B RealWAV] {tag}: encoded z0 shape={list(z0.shape)}", flush=True)
            f_base, _ = _gen(prompt, "none", seed=42, mod_scale=3.0)
            f_inj3, _ = _gen(prompt, "inject_real_wav", seed=42, mod_scale=3.0)
            f_inj6, _ = _gen(prompt, "inject_real_wav", seed=42, mod_scale=6.0)
            cm_b = _clip_m(f_base, cn, ce)
            cm_3 = _clip_m(f_inj3, cn, ce)
            cm_6 = _clip_m(f_inj6, cn, ce)
            row = {
                "tag": tag,
                "z0_shape": list(z0.shape),
                "clip_base": round(cm_b, 5),
                "clip_inj_m3": round(cm_3, 5),
                "clip_inj_m6": round(cm_6, 5),
                "delta_clip_m3": round(cm_3 - cm_b, 5),
                "delta_clip_m6": round(cm_6 - cm_b, 5),
                "mot_base": round(_mot(f_base), 5),
                "mot_inj_m3": round(_mot(f_inj3), 5),
                "mot_inj_m6": round(_mot(f_inj6), 5),
            }
            real_wav_results.append(row)
            print(f"[RealWAV {tag:18s}] ΔCLIP m3={row['delta_clip_m3']:+.4f} m6={row['delta_clip_m6']:+.4f} | mot {row['mot_base']:.4f} -> m3={row['mot_inj_m3']:.4f} m6={row['mot_inj_m6']:.4f}", flush=True)
            media_b64[f"realwav_{tag}_m3.png"] = _frames_to_filmstrip_b64(f_inj3, f"ZERO-TEXT REAL WAV: {tag} (m=3)")
            media_b64[f"realwav_{tag}_m6.png"] = _frames_to_filmstrip_b64(f_inj6, f"ZERO-TEXT REAL WAV: {tag} (m=6)")
            # Resample real wav to 48kHz for MP4 playback
            w48 = torchaudio.functional.resample(torch.tensor(wav_arr, dtype=torch.float32), orig_sr, sample_rate).numpy()
            media_b64[f"realwav_{tag}_m3.mp4"] = _encode_mp4_b64(f_inj3, w48[: int(2.1 * sample_rate)], 24, sample_rate)
    except Exception as e:
        import traceback
        wav_encode_error = traceback.format_exc()
        print(f"[Exp2B] Real WAV block error: {e}\n{wav_encode_error}", flush=True)

    h_tr.remove()
    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[Exp2B] DONE in {wall}s (~${est_cost})", flush=True)
    return {
        "wall_sec": wall,
        "est_cost_usd": est_cost,
        "avae_cfg": {k: str(v) for k, v in avae_cfg.items()},
        "affect_results": affect_results,
        "real_wav_results": real_wav_results,
        "wav_encode_error": wav_encode_error,
        "media_b64": media_b64,
    }


@app.local_entrypoint()
def main():
    out_dir = Path("sound_steered_reality/exp2_window_wav")
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    f_a = run_critical_window_and_dose.spawn()
    f_b = run_real_wav_and_affect_steer.spawn()
    res_a = f_a.get()
    res_b = f_b.get()

    for tag, res in [("exp2a_window_dose", res_a), ("exp2b_realwav_affect", res_b)]:
        media = res.pop("media_b64", {})
        for fn, b64 in media.items():
            (media_dir / fn).write_bytes(base64.b64decode(b64))
        (out_dir / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tot = round(res_a["est_cost_usd"] + res_b["est_cost_usd"], 3)
    print(f"\n=== EXP 2 COMPLETE (${tot:.2f}) -> {out_dir} ===")
