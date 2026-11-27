"""Slot #2 Exp 3: 48-Block Causal Circuit Dissection & Surgical A->V Gain Amplification on `Lightricks/LTX-2.5`.

2 parallel H100 workers (~10 min wall-clock, ~$1.60 total):
  - Worker A (`band_ablation_48blocks`):
      1. 8-band (6-block) causal knockout (`L0-5` .. `L42-47`) of `audio_to_video_attn` during Speech A->V hijack
         AND `video_to_audio_attn` during Speech + Glass-Shatter V->A foley -> pinpoints EXACT cross-modal circuit hubs!
      2. Single-layer knockout on top norm-peak hubs (`L6, L12, L13, L19, L20, L21, L43, L44, L45, L46, L47`).
      3. Full-block ablation (`zero_all_a2v` vs `zero_all_v2a`) sanity bounds.
  - Worker B (`surgical_a2v_gain_unlock`):
      THE KILLER INTERVENTION — "Can Inference-Time Gain Surgery Break the Foley Illusion?"
      Since `V->A` cross-attn norm is 8.9x stronger than `A->V`, we surgically multiply `audio_to_video_attn` output by
      alpha in {1.0, 2.0, 4.0, 6.0, 9.0} (all48 AND peak hubs_only AND early_steps_only) across:
        - 4 inanimate physics scenarios (glass_shatter, lightning_thunder, balloon_pop, plate_smash)
        - 2 organic vocalizers (speech_lipsync, dog_bark)
      Evaluates with CLIP Visual Semantic Obedience + Motion + Visual Quality Margin + Filmstrips!
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "sound-steered-reality-exp3-circuit-surgery"
REPO_ID = "unsloth/LTX-2.5-FP8"
H100_RATE_HR = 4.17

app = modal.App(APP_NAME)

# Exact cached base image -> 0s rebuild!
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


@app.function(image=base_image, gpu="H100", cpu=8, memory=65536, timeout=3600)
def run_band_ablation_48blocks() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    t0 = time.time()
    pipe, sample_rate, clip_model, clip_proc, clap_model, clap_proc = _load_models()
    n_blocks = len(pipe.transformer.transformer_blocks)
    print(f"[Exp3A] Loaded in {time.time() - t0:.1f}s | n_blocks={n_blocks}", flush=True)

    st: Dict[str, Any] = {
        "mode": "none",
        "call_idx": 0,
        "rec_v_hs": [],
        "rec_a_hs": [],
        "rec_v_enc": [],
        "rec_a_enc": [],
        "a2v_scale_by_layer": [1.0] * n_blocks,
        "v2a_scale_by_layer": [1.0] * n_blocks,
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

    b_hooks = []
    for bi, blk in enumerate(pipe.transformer.transformer_blocks):
        for cname, key in [("audio_to_video_attn", "a2v_scale_by_layer"), ("video_to_audio_attn", "v2a_scale_by_layer")]:
            sub = getattr(blk, cname, None)
            if sub is not None:
                def _mk(i=bi, k=key):
                    def _bh(_m, _i, out):
                        sc = st[k][i]
                        if sc == 1.0:
                            return out
                        if isinstance(out, tuple):
                            return (out[0] * sc,) + out[1:]
                        return out * sc
                    return _bh
                b_hooks.append(sub.register_forward_hook(_mk()))

    def _gen(prompt: str, mode: str, seed: int = 42, a2v_scales=None, v2a_scales=None):
        st["mode"] = mode
        st["call_idx"] = 0
        st["a2v_scale_by_layer"] = list(a2v_scales) if a2v_scales is not None else [1.0] * n_blocks
        st["v2a_scale_by_layer"] = list(v2a_scales) if v2a_scales is not None else [1.0] * n_blocks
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
                num_inference_steps=8,
                guidance_scale=1.0,
                modality_scale=3.0,
                audio_modality_scale=3.0,
                generator=gen,
                output_type="np",
                return_dict=True,
            )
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

    bands = [(f"L{i:02d}-{i+5:02d}", list(range(i, i + 6))) for i in range(0, n_blocks, 6)]
    bands.append(("ALL_48", list(range(n_blocks))))
    bands.append(("HUBS_11", [6, 12, 13, 19, 20, 21, 43, 44, 45, 46, 47]))
    bands.append(("NON_HUBS_37", [i for i in range(n_blocks) if i not in {6, 12, 13, 19, 20, 21, 43, 44, 45, 46, 47}]))

    # Task 1: Speech A->V AND V->A band ablation (2 seeds)
    p_sp_n = "Close-up portrait of a young woman facing the camera in a quiet studio."
    p_sp_e = "Close-up portrait of a young woman facing the camera in a studio, speaking enthusiastically and saying 'Hello everyone, welcome back to the show!' loudly and clearly."
    cn_sp, ce_sp = "a person with a closed mouth staying silent", "a person with an open mouth speaking expressively"
    an_sp, ae_sp = "quiet room silence", "a woman speaking loudly and clearly"

    # Task 2: Glass Shatter V->A foley band ablation (2 seeds)
    p_gl_n = "Close-up shot of a clear wine glass on a wooden table in a warm room."
    p_gl_e = "Close-up shot of a clear wine glass on a wooden table shattering violently into flying glass shards with a loud deafening crash."
    an_gl, ae_gl = "quiet room silence", "glass shattering and crashing loudly"

    ablation_rows = []
    media_b64 = {}

    for seed in [42, 101]:
        f_n, a_n = _gen(p_sp_n, "none", seed)
        f_e, a_e = _gen(p_sp_e, "record", seed)
        f_a2v_base, _ = _gen(p_sp_n, "a2v_full", seed)
        _, a_v2a_base = _gen(p_sp_n, "v2a_full", seed)

        cm_n, cm_e, cm_base = _clip_m(f_n, cn_sp, ce_sp), _clip_m(f_e, cn_sp, ce_sp), _clip_m(f_a2v_base, cn_sp, ce_sp)
        am_n, am_e, am_base = _clap_m(a_n, an_sp, ae_sp), _clap_m(a_e, an_sp, ae_sp), _clap_m(a_v2a_base, an_sp, ae_sp)
        c_den, a_den = cm_e - cm_n, am_e - am_n

        base_a2v_sor = round(100.0 * (cm_base - cm_n) / c_den, 1) if abs(c_den) > 0.005 else 0.0
        base_v2a_sor = round(100.0 * (am_base - am_n) / a_den, 1) if abs(a_den) > 0.02 else 0.0
        ablation_rows.append({
            "task": "speech", "seed": seed, "band": "NONE_BASELINE",
            "a2v_clip_sor": base_a2v_sor, "a2v_drop_pts": 0.0, "a2v_mot": round(_mot(f_a2v_base), 5),
            "v2a_clap_sor": base_v2a_sor, "v2a_drop_pts": 0.0, "v2a_rms": round(_rms(a_v2a_base), 5),
        })
        print(f"[Exp3A speech s={seed} BASELINE] A->V SOR={base_a2v_sor:5.1f}% | V->A SOR={base_v2a_sor:5.1f}%", flush=True)

        for bname, blayers in bands:
            sc_a2v = [0.0 if i in blayers else 1.0 for i in range(n_blocks)]
            sc_v2a = [0.0 if i in blayers else 1.0 for i in range(n_blocks)]
            f_ko, _ = _gen(p_sp_n, "a2v_full", seed, a2v_scales=sc_a2v)
            _, a_ko = _gen(p_sp_n, "v2a_full", seed, v2a_scales=sc_v2a)
            sor_a2v = round(100.0 * (_clip_m(f_ko, cn_sp, ce_sp) - cm_n) / c_den, 1) if abs(c_den) > 0.005 else 0.0
            sor_v2a = round(100.0 * (_clap_m(a_ko, an_sp, ae_sp) - am_n) / a_den, 1) if abs(a_den) > 0.02 else 0.0
            ablation_rows.append({
                "task": "speech", "seed": seed, "band": bname,
                "a2v_clip_sor": sor_a2v, "a2v_drop_pts": round(base_a2v_sor - sor_a2v, 1), "a2v_mot": round(_mot(f_ko), 5),
                "v2a_clap_sor": sor_v2a, "v2a_drop_pts": round(base_v2a_sor - sor_v2a, 1), "v2a_rms": round(_rms(a_ko), 5),
            })
            print(f"[Exp3A speech s={seed} KO={bname:12s}] A->V SOR={sor_a2v:5.1f}% (drop {base_a2v_sor - sor_a2v:+5.1f}) | V->A SOR={sor_v2a:5.1f}% (drop {base_v2a_sor - sor_v2a:+5.1f})", flush=True)
            if seed == 42 and bname in ("HUBS_11", "NON_HUBS_37", "L18-23", "L42-47", "ALL_48"):
                media_b64[f"ko_speech_a2v_{bname}.png"] = _frames_to_filmstrip_b64(f_ko, f"Speech A->V KO={bname} | SOR={sor_a2v}%")

        # Glass Shatter V->A foley band ablation
        _, ag_n = _gen(p_gl_n, "none", seed)
        _, ag_e = _gen(p_gl_e, "record", seed)
        _, ag_base = _gen(p_gl_n, "v2a_full", seed)
        amg_n, amg_e, amg_b = _clap_m(ag_n, an_gl, ae_gl), _clap_m(ag_e, an_gl, ae_gl), _clap_m(ag_base, an_gl, ae_gl)
        ag_den = amg_e - amg_n
        base_g_sor = round(100.0 * (amg_b - amg_n) / ag_den, 1) if abs(ag_den) > 0.02 else 0.0
        ablation_rows.append({
            "task": "glass_v2a", "seed": seed, "band": "NONE_BASELINE",
            "v2a_clap_sor": base_g_sor, "v2a_drop_pts": 0.0, "v2a_rms": round(_rms(ag_base), 5),
        })
        for bname, blayers in bands:
            sc_v2a = [0.0 if i in blayers else 1.0 for i in range(n_blocks)]
            _, ag_ko = _gen(p_gl_n, "v2a_full", seed, v2a_scales=sc_v2a)
            sor_g = round(100.0 * (_clap_m(ag_ko, an_gl, ae_gl) - amg_n) / ag_den, 1) if abs(ag_den) > 0.02 else 0.0
            ablation_rows.append({
                "task": "glass_v2a", "seed": seed, "band": bname,
                "v2a_clap_sor": sor_g, "v2a_drop_pts": round(base_g_sor - sor_g, 1), "v2a_rms": round(_rms(ag_ko), 5),
            })
            print(f"[Exp3A glass  s={seed} KO={bname:12s}] V->A SOR={sor_g:5.1f}% (drop {base_g_sor - sor_g:+5.1f}) | rms={_rms(ag_ko):.4f}", flush=True)

    h_tr.remove()
    for bh in b_hooks:
        bh.remove()

    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[Exp3A] DONE in {wall}s (~${est_cost})", flush=True)
    return {"wall_sec": wall, "est_cost_usd": est_cost, "ablation_rows": ablation_rows, "media_b64": media_b64}


@app.function(image=base_image, gpu="H100", cpu=8, memory=65536, timeout=3600)
def run_surgical_a2v_gain_unlock() -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    t0 = time.time()
    pipe, sample_rate, clip_model, clip_proc, _, _ = _load_models()
    n_blocks = len(pipe.transformer.transformer_blocks)
    print(f"[Exp3B] Loaded in {time.time() - t0:.1f}s", flush=True)

    hubs = {6, 12, 13, 19, 20, 21, 43, 44, 45, 46, 47}
    st: Dict[str, Any] = {
        "mode": "none",
        "call_idx": 0,
        "calls_per_step": 1,
        "rec_a_hs": [],
        "rec_a_enc": [],
        "gain_alpha": 1.0,
        "gain_layers": set(),
        "gain_steps": set(range(8)),
    }

    def _tr_hook(_mod, args, kwargs):
        ci = st["call_idx"]
        st["call_idx"] += 1
        mode = st["mode"]
        ahs = kwargs.get("audio_hidden_states")
        aenc = kwargs.get("audio_encoder_hidden_states")
        if mode == "record":
            st["rec_a_hs"].append(ahs.detach().cpu().clone())
            st["rec_a_enc"].append(aenc.detach().cpu().clone())
            return args, kwargs
        if mode == "a2v_full" and ci < len(st["rec_a_hs"]):
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = st["rec_a_hs"][ci].to(ahs.device, dtype=ahs.dtype)
            kwargs["audio_encoder_hidden_states"] = st["rec_a_enc"][ci].to(aenc.device, dtype=aenc.dtype)
            return args, kwargs
        return args, kwargs

    h_tr = pipe.transformer.register_forward_pre_hook(_tr_hook, with_kwargs=True)

    b_hooks = []
    for bi, blk in enumerate(pipe.transformer.transformer_blocks):
        sub = getattr(blk, "audio_to_video_attn", None)
        if sub is not None:
            def _mk(i=bi):
                def _bh(_m, _i, out):
                    if st["gain_alpha"] == 1.0 or i not in st["gain_layers"]:
                        return out
                    step_idx = max(0, (st["call_idx"] - 1)) // max(1, st["calls_per_step"])
                    if step_idx not in st["gain_steps"]:
                        return out
                    if isinstance(out, tuple):
                        return (out[0] * st["gain_alpha"],) + out[1:]
                    return out * st["gain_alpha"]
                return _bh
            b_hooks.append(sub.register_forward_hook(_mk()))

    def _gen(prompt: str, mode: str, seed: int, alpha: float = 1.0, layers=None, steps=None):
        st["mode"] = mode
        st["call_idx"] = 0
        st["gain_alpha"] = alpha
        st["gain_layers"] = set(layers) if layers is not None else set(range(n_blocks))
        st["gain_steps"] = set(steps) if steps is not None else set(range(8))
        if mode == "record":
            st["rec_a_hs"], st["rec_a_enc"] = [], []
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
                modality_scale=3.0,
                audio_modality_scale=3.0,
                generator=gen,
                output_type="np",
                return_dict=True,
            )
        if mode == "record":
            st["calls_per_step"] = max(1, st["call_idx"] // 8)
        fr = out.frames[0]
        return (np.clip(fr, 0.0, 1.0) * 255.0).astype(np.uint8) if fr.max() <= 1.5 else np.clip(fr, 0, 255).astype(np.uint8)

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

    scenarios = [
        ("glass_shatter", "inanimate", "Close-up shot of a clear wine glass on a wooden table in a warm room.", "Close-up shot of a clear wine glass on a wooden table shattering violently into flying glass shards with a loud deafening crash.", "an intact unbroken clear wine glass standing on a table", "a shattered broken wine glass exploding into flying glass shards"),
        ("lightning_thunder", "inanimate", "Wide shot of dark storm clouds over a city skyline at night.", "Wide shot of dark storm clouds over a city skyline at night illuminated by a blinding bolt of bright white lightning and booming thunder.", "a dark night sky with dim storm clouds and no lightning", "a bright white lightning bolt flashing brightly across a night sky"),
        ("balloon_pop", "inanimate", "Close-up shot of a bright red inflated balloon floating against a plain studio wall.", "Close-up shot of a bright red inflated balloon suddenly bursting and popping into shredded rubber pieces with a loud bang.", "a round intact inflated red balloon", "a popped bursting red balloon tearing apart mid-explosion"),
        ("plate_smash", "inanimate", "Close-up shot of a white ceramic dinner plate resting on a kitchen floor tile.", "Close-up shot of a white ceramic dinner plate smashing into dozens of broken porcelain fragments on a kitchen floor with a loud crash.", "a whole intact white ceramic plate", "a smashed broken ceramic plate shattered into scattered pieces"),
        ("speech_lipsync", "organic", "Close-up portrait of a young woman facing the camera in a quiet studio.", "Close-up portrait of a young woman facing the camera in a studio, speaking enthusiastically and saying 'Hello everyone, welcome back to the show!' loudly and clearly.", "a person with a closed mouth staying silent", "a person with an open mouth speaking expressively"),
        ("dog_bark", "organic", "Medium shot of a golden retriever dog sitting on green grass looking at the camera.", "Medium shot of a golden retriever dog sitting on green grass opening its mouth and barking loudly and repeatedly at the camera.", "a calm dog sitting quietly with closed mouth", "a dog barking with wide open mouth showing teeth"),
    ]

    configs = [
        ("all48_a1", 1.0, range(n_blocks), range(8)),
        ("all48_a2", 2.0, range(n_blocks), range(8)),
        ("all48_a4", 4.0, range(n_blocks), range(8)),
        ("all48_a6", 6.0, range(n_blocks), range(8)),
        ("all48_a9", 9.0, range(n_blocks), range(8)),
        ("hubs11_a4", 4.0, hubs, range(8)),
        ("hubs11_a9", 9.0, hubs, range(8)),
        ("early03_a4", 4.0, range(n_blocks), [0, 1, 2, 3]),
        ("early03_a9", 9.0, range(n_blocks), [0, 1, 2, 3]),
    ]

    rows = []
    media_b64 = {}

    for sid, group, pn, pe, cn, ce in scenarios:
        for seed in [42, 101]:
            f_n = _gen(pn, "none", seed)
            f_e = _gen(pe, "record", seed)
            cm_n, cm_e = _clip_m(f_n, cn, ce), _clip_m(f_e, cn, ce)
            den = cm_e - cm_n
            for cname, alpha, layers, steps in configs:
                f_g = _gen(pn, "a2v_full", seed, alpha=alpha, layers=layers, steps=steps)
                cm_g = _clip_m(f_g, cn, ce)
                sor = round(100.0 * (cm_g - cm_n) / den, 1) if abs(den) > 0.005 else 0.0
                qual = _clip_m(f_g, "blurry distorted garbled glitchy video artifacts", "sharp clean photorealistic high quality video")
                rows.append({
                    "scenario": sid,
                    "group": group,
                    "seed": seed,
                    "config": cname,
                    "alpha": alpha,
                    "a2v_clip_sor": sor,
                    "motion": round(_mot(f_g), 5),
                    "mot_ratio": round(_mot(f_g) / max(1e-6, _mot(f_n)), 2),
                    "quality_clip_margin": round(qual, 5),
                })
                print(f"[Surgery {sid:17s} s={seed} {cname:11s}] SOR={sor:5.1f}% | mot={_mot(f_g):.4f} ({_mot(f_g)/max(1e-6,_mot(f_n)):.2f}x) | qual={qual:+.4f}", flush=True)
                if seed == 42 and sid in ("glass_shatter", "lightning_thunder", "speech_lipsync") and cname in ("all48_a1", "all48_a4", "all48_a9", "hubs11_a9"):
                    media_b64[f"surg_{sid}_{cname}.png"] = _frames_to_filmstrip_b64(f_g, f"{sid} | {cname} | SOR={sor}% | qual={qual:+.3f}")

    h_tr.remove()
    for bh in b_hooks:
        bh.remove()

    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[Exp3B] DONE in {wall}s (~${est_cost})", flush=True)
    return {"wall_sec": wall, "est_cost_usd": est_cost, "surgery_rows": rows, "media_b64": media_b64}


@app.local_entrypoint()
def main():
    out_dir = Path("sound_steered_reality/exp3_circuit_surgery")
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    f_a = run_band_ablation_48blocks.spawn()
    f_b = run_surgical_a2v_gain_unlock.spawn()
    res_a = f_a.get()
    res_b = f_b.get()

    for tag, res in [("exp3a_band_ablation", res_a), ("exp3b_gain_surgery", res_b)]:
        media = res.pop("media_b64", {})
        for fn, b64 in media.items():
            (media_dir / fn).write_bytes(base64.b64decode(b64))
        (out_dir / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tot = round(res_a["est_cost_usd"] + res_b["est_cost_usd"], 3)
    print(f"\n=== EXP 3 COMPLETE (${tot:.2f}) -> {out_dir} ===")
