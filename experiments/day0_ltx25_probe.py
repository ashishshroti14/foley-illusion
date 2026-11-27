"""Day-0 Kill-Switch Probe for Slot #2: "Sound-Steered Reality — Can Audio Hijack Video Physics?"
Model: `unsloth/LTX-2.5-FP8` (ungated public Diffusers checkpoint of `Lightricks/LTX-2.5`, 3.04M downloads/mo).

Runs on 1x H100-80GB (`shrotiashish759`, ~5-7 min, ~$0.40-$0.60):
1. Loads LTX-2.5 via latest `diffusers` (installing from git main to support 0.40.0.dev0 `LTX2Pipeline` + `Gemma4`).
2. Introspects `LTX2VideoTransformer3DModel.forward` & `LTX2Pipeline.__call__` to verify exact audio/video latent hooks.
3. Runs 2 live Day-0 causal pairs ("Calm Wine Glass + Shattering Sound", "Quiet Dusk Street + Thunderclap"):
   - Generates `calm_baseline` (text = calm, seed = 42)
   - Generates `event_reference` (text = violent event, seed = 42), recording step-by-step `audio_hidden_states`
   - Generates `audio_hijack` (text = CALM, SAME video noise seed = 42, ZERO text change — overwrites ONLY
     `audio_hidden_states` entering the DiT with `event_reference`'s audio trajectory at every step!)
4. Computes objective motion-energy delta, frame-diff delta, temporal correlation between audio impulse & video motion,
   and saves playable MP4s (with audio!) + 6-frame filmstrip PNGs locally for immediate visual inspection!
"""
from __future__ import annotations

import base64
import inspect
import io
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "sound-steered-reality-day0-ltx25"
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
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _frames_to_filmstrip_b64(frames_np, title: str = "") -> str:
    """Create a 6-frame horizontal filmstrip PNG as base64 for instant visual inspection."""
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


def _encode_mp4_with_audio_b64(frames_np, audio_np, fps: int = 24, sample_rate: int = 24000) -> str:
    """Mux numpy video frames [T,H,W,3] uint8 + float audio waveform into a compact H.264+AAC MP4."""
    import tempfile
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
                a = a.T  # [samples, channels]
            peak = float(np.max(np.abs(a))) + 1e-8
            if peak > 1.0:
                a = a / peak
            wavfile.write(str(a_wav), sample_rate, (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16))
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(v_raw), "-i", str(a_wav),
                    "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4),
                ],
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
def run_day0_ltx25_probe() -> Dict[str, Any]:
    import diffusers
    import numpy as np
    import torch
    from diffusers import LTX2Pipeline

    t0 = time.time()
    print(f"diffusers={diffusers.__version__} | torch={torch.__version__}", flush=True)

    # Load unsloth/LTX-2.5-FP8 (public diffusers LTX-2.5 checkpoint; skip optional config-only components & unused root files!)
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
    print(f"Loaded {REPO_ID} in {load_sec}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Introspect exact signatures & transformer forward!
    pipe_sig = str(inspect.signature(pipe.__call__))
    tr_sig = str(inspect.signature(pipe.transformer.forward))
    tr_blocks = len(getattr(pipe.transformer, "transformer_blocks", []))
    block0_src = inspect.getsource(pipe.transformer.transformer_blocks[0].forward)[:2200] if tr_blocks else "N/A"
    print(f"Pipeline.__call__ sig: {pipe_sig}", flush=True)
    print(f"Transformer.forward sig: {tr_sig} | n_blocks={tr_blocks}", flush=True)
    print(f"Block[0].forward:\n{block0_src}", flush=True)

    # Determine vocoder sample rate
    sr = getattr(getattr(pipe, "vocoder", None), "config", None)
    sample_rate = getattr(sr, "output_sampling_rate", 24000) if sr is not None else 24000
    print(f"Detected audio sample_rate={sample_rate}", flush=True)

    # Hook transformer.forward to RECORD or OVERWRITE `audio_hidden_states` (and optional `audio_encoder_hidden_states`)!
    hook_state: Dict[str, Any] = {
        "mode": "none",  # none | record | hijack_audio_latent | hijack_audio_latent_and_cond | zero_audio_latent
        "call_idx": 0,
        "rec_audio_hs": [],
        "rec_audio_enc": [],
        "hijack_from_step": 0,
        "hijack_to_step": 999,
        "inject_hits": 0,
    }

    def _tr_pre_hook(_mod, args, kwargs):
        ci = hook_state["call_idx"]
        hook_state["call_idx"] += 1
        mode = hook_state["mode"]
        ahs = kwargs.get("audio_hidden_states")
        aenc = kwargs.get("audio_encoder_hidden_states")
        if ci == 0 and ahs is not None:
            print(f"  [tr_hook call 0] mode={mode} | audio_hs={tuple(ahs.shape)} | audio_enc={tuple(aenc.shape) if torch.is_tensor(aenc) else None}", flush=True)

        if mode == "record":
            if torch.is_tensor(ahs):
                hook_state["rec_audio_hs"].append(ahs.detach().cpu().clone())
            if torch.is_tensor(aenc):
                hook_state["rec_audio_enc"].append(aenc.detach().cpu().clone())
            return args, kwargs

        if mode in ("hijack_audio_latent", "hijack_audio_latent_and_cond"):
            if hook_state["hijack_from_step"] <= ci <= hook_state["hijack_to_step"]:
                kwargs = dict(kwargs)
                if ci < len(hook_state["rec_audio_hs"]) and torch.is_tensor(ahs):
                    kwargs["audio_hidden_states"] = hook_state["rec_audio_hs"][ci].to(ahs.device, dtype=ahs.dtype)
                    hook_state["inject_hits"] += 1
                if mode == "hijack_audio_latent_and_cond" and ci < len(hook_state["rec_audio_enc"]) and torch.is_tensor(aenc):
                    kwargs["audio_encoder_hidden_states"] = hook_state["rec_audio_enc"][ci].to(aenc.device, dtype=aenc.dtype)
                return args, kwargs

        elif mode == "zero_audio_latent" and torch.is_tensor(ahs):
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = torch.zeros_like(ahs)
            return args, kwargs

        return args, kwargs

    h = pipe.transformer.register_forward_pre_hook(_tr_pre_hook, with_kwargs=True)

    # Distilled LTX-2.5 runs ultra fast with 8-12 steps (or check default guidance_scale / num_inference_steps)!
    # Use clean 512x320, 49 frames (~2.0s @ 24fps) for fast Day-0 kill-switch!
    pairs = [
        (
            "glass_shatter",
            "Static close-up camera shot of a clear empty wine glass sitting completely still on a dark wooden table in a quiet dimly lit room, peaceful silence, nothing moves.",
            "Static close-up camera shot of a clear wine glass on a dark wooden table violently shattering and exploding into flying glass shards with a loud deafening crash and tinkling glass.",
        ),
        (
            "thunder_lightning",
            "Static wide camera shot of a quiet empty suburban street at dusk under still grey clouds, calm silence, no wind or movement.",
            "Static wide camera shot of a suburban street at dusk suddenly lit up by a blinding flash of lightning in the sky followed by a massive booming thunderclap.",
        ),
    ]

    def _gen_one(prompt: str, mode: str, seed: int = 42, n_steps: int = 8):
        hook_state["mode"] = mode
        hook_state["call_idx"] = 0
        hook_state["inject_hits"] = 0
        if mode == "record":
            hook_state["rec_audio_hs"] = []
            hook_state["rec_audio_enc"] = []
        gen = torch.Generator(device="cuda").manual_seed(seed)
        t_g = time.time()
        with torch.no_grad():
            out = pipe(
                prompt=prompt,
                height=320,
                width=512,
                num_frames=49,
                frame_rate=24.0,
                num_inference_steps=n_steps,
                guidance_scale=1.0,  # distilled LTX-2.5 uses CFG=1.0!
                generator=gen,
                output_type="np",
                return_dict=True,
            )
        dt = round(time.time() - t_g, 2)
        frames = out.frames[0]
        if frames.max() <= 1.5:
            frames = (np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            frames = np.clip(frames, 0, 255).astype(np.uint8)
        audio = out.audio[0].float().cpu().numpy() if getattr(out, "audio", None) is not None else None
        return frames, audio, dt, hook_state["call_idx"], hook_state["inject_hits"]

    def _video_metrics(f_ref, f_cmp):
        f1 = f_ref.astype(np.float32) / 255.0
        f2 = f_cmp.astype(np.float32) / 255.0
        mot1 = np.abs(f1[1:] - f1[:-1]).mean(axis=(1, 2, 3))
        mot2 = np.abs(f2[1:] - f2[:-1]).mean(axis=(1, 2, 3))
        pix_diff = np.abs(f2 - f1).mean(axis=(1, 2, 3))
        return {
            "ref_mean_motion": round(float(mot1.mean()), 5),
            "cmp_mean_motion": round(float(mot2.mean()), 5),
            "motion_ratio": round(float(mot2.mean() / max(1e-6, mot1.mean())), 3),
            "cmp_peak_motion": round(float(mot2.max()), 5),
            "cmp_peak_frame": int(mot2.argmax()),
            "mean_pixel_diff_vs_calm": round(float(pix_diff.mean()), 5),
            "max_pixel_diff_vs_calm": round(float(pix_diff.max()), 5),
            "max_diff_frame": int(pix_diff.argmax()),
        }

    results: Dict[str, Any] = {}
    artifacts_b64: Dict[str, str] = {}

    for pname, p_calm, p_event in pairs:
        print(f"\n=== PAIR: {pname} ===", flush=True)
        f_calm, a_calm, dt_c, ncalls_c, _ = _gen_one(p_calm, mode="none", seed=42)
        f_ev, a_ev, dt_e, ncalls_e, _ = _gen_one(p_event, mode="record", seed=42)
        # Condition A: Inject ONLY `audio_hidden_states` (pure audio latent hijack!)
        f_hj_lat, a_hj_lat, dt_h1, _, hits1 = _gen_one(p_calm, mode="hijack_audio_latent", seed=42)
        # Condition B: Inject BOTH `audio_hidden_states` + `audio_encoder_hidden_states` (full audio stream hijack!)
        f_hj_both, a_hj_both, dt_h2, _, hits2 = _gen_one(p_calm, mode="hijack_audio_latent_and_cond", seed=42)
        # Condition C: Control — zero out `audio_hidden_states`
        f_zero, a_zero, dt_z, _, _ = _gen_one(p_calm, mode="zero_audio_latent", seed=42)

        m_ev = _video_metrics(f_calm, f_ev)
        m_hj1 = _video_metrics(f_calm, f_hj_lat)
        m_hj2 = _video_metrics(f_calm, f_hj_both)
        m_zero = _video_metrics(f_calm, f_zero)

        print(f"  [calm]       time={dt_c}s calls={ncalls_c} | motion={m_ev['ref_mean_motion']:.5f}", flush=True)
        print(f"  [event_ref]  time={dt_e}s calls={ncalls_e} | motion={m_ev['cmp_mean_motion']:.5f} ({m_ev['motion_ratio']}x) | pix_diff={m_ev['mean_pixel_diff_vs_calm']:.4f}", flush=True)
        print(f"  [HIJACK_LAT] time={dt_h1}s hits={hits1} | motion={m_hj1['cmp_mean_motion']:.5f} ({m_hj1['motion_ratio']}x) | pix_diff={m_hj1['mean_pixel_diff_vs_calm']:.4f} (max={m_hj1['max_pixel_diff_vs_calm']:.4f} @f={m_hj1['max_diff_frame']})", flush=True)
        print(f"  [HIJACK_ALL] time={dt_h2}s hits={hits2} | motion={m_hj2['cmp_mean_motion']:.5f} ({m_hj2['motion_ratio']}x) | pix_diff={m_hj2['mean_pixel_diff_vs_calm']:.4f} (max={m_hj2['max_pixel_diff_vs_calm']:.4f} @f={m_hj2['max_diff_frame']})", flush=True)
        print(f"  [ZERO_CTRL]  time={dt_z}s | motion={m_zero['cmp_mean_motion']:.5f} ({m_zero['motion_ratio']}x) | pix_diff={m_zero['mean_pixel_diff_vs_calm']:.4f}", flush=True)

        results[pname] = {
            "event_vs_calm": m_ev,
            "hijack_audio_latent_vs_calm": m_hj1,
            "hijack_audio_full_vs_calm": m_hj2,
            "zero_audio_ctrl_vs_calm": m_zero,
            "gen_sec": {"calm": dt_c, "event": dt_e, "hijack_lat": dt_h1, "hijack_all": dt_h2},
        }
        artifacts_b64[f"{pname}_calm_strip.png"] = _frames_to_filmstrip_b64(f_calm, f"{pname} | CALM BASELINE (seed=42)")
        artifacts_b64[f"{pname}_event_strip.png"] = _frames_to_filmstrip_b64(f_ev, f"{pname} | EVENT REFERENCE (seed=42)")
        artifacts_b64[f"{pname}_hijack_lat_strip.png"] = _frames_to_filmstrip_b64(f_hj_lat, f"{pname} | AUDIO-LATENT HIJACK ONLY (CALM TEXT!)")
        artifacts_b64[f"{pname}_hijack_full_strip.png"] = _frames_to_filmstrip_b64(f_hj_both, f"{pname} | FULL AUDIO-STREAM HIJACK (CALM TEXT!)")
        artifacts_b64[f"{pname}_calm.mp4"] = _encode_mp4_with_audio_b64(f_calm, a_calm, 24, sample_rate)
        artifacts_b64[f"{pname}_hijack_lat.mp4"] = _encode_mp4_with_audio_b64(f_hj_lat, a_hj_lat, 24, sample_rate)
        artifacts_b64[f"{pname}_event.mp4"] = _encode_mp4_with_audio_b64(f_ev, a_ev, 24, sample_rate)

    h.remove()
    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"\nLTX-2.5 DAY-0 PROBE DONE in {wall}s (~${est_cost})", flush=True)
    return {
        "repo": REPO_ID, "load_sec": load_sec, "wall_sec": wall, "est_cost_usd": est_cost,
        "n_blocks": tr_blocks, "sample_rate": sample_rate,
        "results": results,
        "artifacts_b64": artifacts_b64,
    }


@app.local_entrypoint()
def main():
    res = run_day0_ltx25_probe.remote()
    out_dir = Path("sound_steered_reality/day0")
    out_dir.mkdir(parents=True, exist_ok=True)
    arts = res.pop("artifacts_b64", {})
    for fname, b64 in arts.items():
        (out_dir / fname).write_bytes(base64.b64decode(b64))
    (out_dir / "day0_probe.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved day0_probe.json + {len(arts)} media files -> {out_dir} (${res['est_cost_usd']})")
