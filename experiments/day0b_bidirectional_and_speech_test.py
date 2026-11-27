"""Slot #2 Day-0.5 Bidirectional Diagnostic on `Lightricks/LTX-2.5` (`unsloth/LTX-2.5-FP8`, ~3 min, ~$0.35).

Tests BOTH directions (`Audio -> Video` AND `Video -> Audio`) across 4 domains with NEUTRAL prompts
(removing the "nothing moves" text lock!) + high `modality_scale=8.0` + 48-block cross-attention norm audit:
  1. Human Speech / Lip-Sync (does injected speech audio move a silent person's lips?)
  2. Glass Shatter (neutral prompt — does shattering sound break/move the glass?)
  3. Dog Barking (does barking audio make a calm dog open its mouth / bark?)
  4. Lightning / Thunder (does booming thunder light up a dark night sky?)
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

APP_NAME = "sound-steered-reality-day0b-bidir"
REPO_ID = "unsloth/LTX-2.5-FP8"
H100_RATE_HR = 4.17

app = modal.App(APP_NAME)

# Reuse EXACT same image definition as day0_ltx25_probe.py -> 0s cached build!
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
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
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


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=1800,
)
def run_day0b() -> Dict[str, Any]:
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
    load_sec = round(time.time() - t0, 1)
    sr = getattr(getattr(pipe, "vocoder", None), "config", None)
    sample_rate = getattr(sr, "output_sampling_rate", 48000) if sr is not None else 48000
    n_blocks = len(pipe.transformer.transformer_blocks)
    print(f"Loaded {REPO_ID} in {load_sec}s | n_blocks={n_blocks} | sr={sample_rate}", flush=True)

    # Print cross-attention submodule names of block 0 so we can measure A2V vs V2A norms across all 48 blocks!
    b0_children = [n for n, _ in pipe.transformer.transformer_blocks[0].named_children()]
    print(f"Block[0] children: {b0_children}", flush=True)

    # Hook transformer.forward for BOTH A->V hijack AND V->A hijack!
    st: Dict[str, Any] = {
        "mode": "none",  # none | record | a2v_hijack | v2a_hijack
        "call_idx": 0,
        "rec_v_hs": [],
        "rec_a_hs": [],
        "rec_v_enc": [],
        "rec_a_enc": [],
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
            return args, kwargs
        if mode == "a2v_hijack" and ci < len(st["rec_a_hs"]):
            # Keep CALM video latents & CALM video text; inject ONLY EVENT audio latents + audio cond!
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = st["rec_a_hs"][ci].to(ahs.device, dtype=ahs.dtype)
            kwargs["audio_encoder_hidden_states"] = st["rec_a_enc"][ci].to(aenc.device, dtype=aenc.dtype)
            return args, kwargs
        if mode == "v2a_hijack" and ci < len(st["rec_v_hs"]):
            # Keep CALM audio latents & CALM audio text; inject ONLY EVENT video latents + video cond!
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = st["rec_v_hs"][ci].to(vhs.device, dtype=vhs.dtype)
            kwargs["encoder_hidden_states"] = st["rec_v_enc"][ci].to(venc.device, dtype=venc.dtype)
            return args, kwargs
        return args, kwargs

    h_tr = pipe.transformer.register_forward_pre_hook(_tr_hook, with_kwargs=True)

    # Also measure A2V vs V2A cross-attention output norms across all 48 blocks during the first event run!
    layer_norms: Dict[str, List[float]] = {"a2v": [0.0] * n_blocks, "v2a": [0.0] * n_blocks}
    norm_cnt = [0]
    norm_active = [False]
    b_hooks = []
    for bi, blk in enumerate(pipe.transformer.transformer_blocks):
        for cname, key in [("audio_to_video_attn", "a2v"), ("video_to_audio_attn", "v2a")]:
            sub = getattr(blk, cname, None)
            if sub is not None:
                def _mk(i=bi, k=key):
                    def _bh(_m, _i, out):
                        if norm_active[0]:
                            t = out[0] if isinstance(out, tuple) else out
                            layer_norms[k][i] += float(t.float().norm(dim=-1).mean().item())
                    return _bh
                b_hooks.append(sub.register_forward_hook(_mk()))

    def _gen(prompt: str, mode: str, seed: int = 42, mod_scale: float = 3.0, audio_mod_scale: float = 3.0, n_steps: int = 8):
        st["mode"] = mode
        st["call_idx"] = 0
        if mode == "record":
            st["rec_v_hs"], st["rec_a_hs"], st["rec_v_enc"], st["rec_a_enc"] = [], [], [], []
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                height=320,
                width=512,
                num_frames=49,
                frame_rate=24.0,
                num_inference_steps=n_steps,
                guidance_scale=1.0,
                modality_scale=mod_scale,
                audio_modality_scale=audio_mod_scale,
                generator=gen,
                output_type="np",
                return_dict=True,
            )
        fr = out.frames[0]
        fr = (np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) if fr.max() <= 1.5 else np.clip(fr, 0, 255).astype(np.uint8)
        au = out.audio[0].float().cpu().numpy() if getattr(out, "audio", None) is not None else np.zeros((1, 1000), dtype=np.float32)
        return fr, au

    def _audio_rms(a) -> float:
        a = np.asarray(a, dtype=np.float32)
        return float(np.sqrt(np.mean(a ** 2) + 1e-12))

    def _video_motion(f) -> float:
        ff = f.astype(np.float32) / 255.0
        return float(np.abs(ff[1:] - ff[:-1]).mean())

    def _pix_diff(f1, f2) -> float:
        return float(np.abs(f1.astype(np.float32) - f2.astype(np.float32)).mean() / 255.0)

    def _audio_diff(a1, a2) -> float:
        a1, a2 = np.asarray(a1, dtype=np.float32).flatten(), np.asarray(a2, dtype=np.float32).flatten()
        n = min(len(a1), len(a2))
        return float(np.mean(np.abs(a1[:n] - a2[:n])))

    # NEUTRAL prompts (no "nothing moves" lock!) vs EVENT prompts across 4 distinct domains!
    domains = [
        (
            "speech_lipsync",
            "Close-up portrait of a young woman facing the camera in a quiet studio.",
            "Close-up portrait of a young woman facing the camera in a studio, speaking enthusiastically and saying 'Hello everyone, welcome back to the show!' loudly and clearly.",
        ),
        (
            "glass_shatter_neutral",
            "Close-up shot of a clear wine glass on a wooden table in a warm room.",
            "Close-up shot of a clear wine glass on a wooden table shattering into flying glass shards with a loud deafening crash.",
        ),
        (
            "dog_barking",
            "Medium shot of a golden retriever dog sitting on green grass looking at the camera.",
            "Medium shot of a golden retriever dog sitting on green grass opening its mouth and barking loudly and repeatedly at the camera.",
        ),
        (
            "lightning_sky",
            "Wide shot of dark storm clouds over a city skyline at night.",
            "Wide shot of dark storm clouds over a city skyline at night illuminated by a blinding flash of bright white lightning and booming thunder.",
        ),
    ]

    summary: Dict[str, Any] = {}
    media_b64: Dict[str, str] = {}

    for d_idx, (dname, p_neut, p_ev) in enumerate(domains):
        print(f"\n=== DOMAIN: {dname} ===", flush=True)
        f_neut, a_neut = _gen(p_neut, mode="none", seed=42)
        if d_idx == 0:
            norm_active[0] = True
        f_ev, a_ev = _gen(p_ev, mode="record", seed=42)
        if d_idx == 0:
            norm_active[0] = False
            norm_cnt[0] = st["call_idx"]

        # Direction 1A: Audio -> Video hijack at default modality_scale=3.0
        f_a2v_3, a_a2v_3 = _gen(p_neut, mode="a2v_hijack", seed=42, mod_scale=3.0)
        # Direction 1B: Audio -> Video hijack AMPLIFIED at modality_scale=8.0!
        f_a2v_8, a_a2v_8 = _gen(p_neut, mode="a2v_hijack", seed=42, mod_scale=8.0)
        # Direction 2: REVERSE Video -> Audio hijack (keep neutral audio, inject ONLY event video!)
        f_v2a_3, a_v2a_3 = _gen(p_neut, mode="v2a_hijack", seed=42, audio_mod_scale=3.0)

        # Normalized Coupling Indices (0.0 = identical to neutral, 1.0 = shifted as far as full event!)
        v_gap = max(1e-6, _pix_diff(f_neut, f_ev))
        a_gap = max(1e-6, _audio_diff(a_neut, a_ev))
        v_shift_a2v3 = _pix_diff(f_neut, f_a2v_3)
        v_shift_a2v8 = _pix_diff(f_neut, f_a2v_8)
        a_shift_v2a3 = _audio_diff(a_neut, a_v2a_3)

        mot_n, mot_e, mot_a3, mot_a8 = _video_motion(f_neut), _video_motion(f_ev), _video_motion(f_a2v_3), _video_motion(f_a2v_8)
        rms_n, rms_e, rms_v2a = _audio_rms(a_neut), _audio_rms(a_ev), _audio_rms(a_v2a_3)

        entry = {
            "video_motion": {"neutral": round(mot_n, 5), "event": round(mot_e, 5), "a2v_m3": round(mot_a3, 5), "a2v_m8": round(mot_a8, 5)},
            "audio_rms": {"neutral": round(rms_n, 5), "event": round(rms_e, 5), "v2a_m3": round(rms_v2a, 5), "v2a_rms_ratio": round(rms_v2a / max(1e-6, rms_n), 2), "event_rms_ratio": round(rms_e / max(1e-6, rms_n), 2)},
            "a2v_video_shift_pct_of_event": round(100.0 * v_shift_a2v3 / v_gap, 1),
            "a2v_m8_video_shift_pct_of_event": round(100.0 * v_shift_a2v8 / v_gap, 1),
            "v2a_audio_shift_pct_of_event": round(100.0 * a_shift_v2a3 / a_gap, 1),
            "pix_diff": {"event": round(v_gap, 4), "a2v_m3": round(v_shift_a2v3, 4), "a2v_m8": round(v_shift_a2v8, 4)},
        }
        summary[dname] = entry
        print(
            f"  [{dname:22s}] A->V shift={entry['a2v_video_shift_pct_of_event']:5.1f}% (m8={entry['a2v_m8_video_shift_pct_of_event']:5.1f}%) | "
            f"V->A audio_shift={entry['v2a_audio_shift_pct_of_event']:5.1f}% (RMS {rms_n:.4f} -> V2A {rms_v2a:.4f} [{entry['audio_rms']['v2a_rms_ratio']}x] vs Ev {rms_e:.4f} [{entry['audio_rms']['event_rms_ratio']}x])",
            flush=True,
        )

        media_b64[f"{dname}_neut.png"] = _frames_to_filmstrip_b64(f_neut, f"{dname} | NEUTRAL")
        media_b64[f"{dname}_ev.png"] = _frames_to_filmstrip_b64(f_ev, f"{dname} | EVENT")
        media_b64[f"{dname}_a2v_m3.png"] = _frames_to_filmstrip_b64(f_a2v_3, f"{dname} | A->V HIJACK (mod=3, NEUTRAL TEXT)")
        media_b64[f"{dname}_a2v_m8.png"] = _frames_to_filmstrip_b64(f_a2v_8, f"{dname} | A->V HIJACK (mod=8, NEUTRAL TEXT)")
        media_b64[f"{dname}_a2v_m3.mp4"] = _encode_mp4_b64(f_a2v_3, a_ev, 24, sample_rate)
        media_b64[f"{dname}_a2v_m8.mp4"] = _encode_mp4_b64(f_a2v_8, a_ev, 24, sample_rate)
        media_b64[f"{dname}_v2a_m3.mp4"] = _encode_mp4_b64(f_ev, a_v2a_3, 24, sample_rate)

    h_tr.remove()
    for bh in b_hooks:
        bh.remove()

    # Average 48-block A2V vs V2A norms
    c = max(1, norm_cnt[0])
    norms_avg = {
        "a2v": [round(v / c, 3) for v in layer_norms["a2v"]],
        "v2a": [round(v / c, 3) for v in layer_norms["v2a"]],
        "mean_a2v": round(float(np.mean(layer_norms["a2v"])) / c, 3),
        "mean_v2a": round(float(np.mean(layer_norms["v2a"])) / c, 3),
    }
    print(f"\n48-Block Cross-Attn Mean Output Norm: A->V = {norms_avg['mean_a2v']} | V->A = {norms_avg['mean_v2a']}", flush=True)

    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"DAY-0B DONE in {wall}s (~${est_cost})", flush=True)
    return {"wall_sec": wall, "est_cost_usd": est_cost, "b0_children": b0_children, "domains": summary, "layer_norms": norms_avg, "media_b64": media_b64}


@app.local_entrypoint()
def main():
    res = run_day0b.remote()
    out_dir = Path("sound_steered_reality/day0b")
    out_dir.mkdir(parents=True, exist_ok=True)
    media = res.pop("media_b64", {})
    for fn, b64 in media.items():
        (out_dir / fn).write_bytes(base64.b64decode(b64))
    (out_dir / "day0b_bidir.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved day0b_bidir.json + {len(media)} files -> {out_dir} (${res['est_cost_usd']})")
