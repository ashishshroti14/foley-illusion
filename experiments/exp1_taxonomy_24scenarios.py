"""Slot #2 Exp 1: 24-Scenario Bidirectional Cross-Modal Taxonomy on `Lightricks/LTX-2.5` (`unsloth/LTX-2.5-FP8`).

4 parallel H100 workers (1 per taxonomic category) x 6 scenarios x 3 seeds x 7 conditions = 504 clips (~12 min wall-clock, ~$3 total):
  Categories:
    1. human_vocal        (speech, laughter, screaming, singing, coughing, whispering)
    2. animal_vocal       (dog_bark, cat_meow, rooster_crow, lion_roar, bird_chirp, cow_moo)
    3. inanimate_sudden   (glass_shatter, lightning_thunder, balloon_pop, door_slam, fireworks_explode, plate_smash)
    4. ambient_mechanical (heavy_rain, waterfall_splash, passing_train, chainsaw_cut, fireplace_crackle, wind_candle)

  Conditions per (scenario, seed):
    - neutral        : Neutral prompt (baseline video + audio)
    - event          : Event prompt (recorded video/audio latents + text embeddings)
    - a2v_pure_m3    : PURE audio_hidden_states ONLY (neutral audio_encoder_hidden_states!), mod_scale=3.0
    - a2v_full_m3    : audio_hidden_states + audio_encoder_hidden_states, mod_scale=3.0
    - a2v_full_m8    : audio_hidden_states + audio_encoder_hidden_states, mod_scale=8.0
    - v2a_pure_m3    : PURE video hidden_states ONLY (neutral video encoder_hidden_states!), audio_mod_scale=3.0
    - v2a_full_m3    : video hidden_states + video encoder_hidden_states, audio_mod_scale=3.0

  Objective Evaluation (on-GPU inside each worker):
    - CLIP (`openai/clip-vit-large-patch14`) Visual Event Margin & Semantic Obedience Ratio (SOR_a2v)
    - CLAP (`laion/clap-htsat-unfused`) Audio Event Margin & Semantic Obedience Ratio (SOR_v2a)
    - Pixel motion, ROI center-vs-border motion ratio, max luma flash, edge-burst delta, Audio RMS ratio,
      Log-Mel spectrogram cosine similarity & envelope correlation, plus 48-block A->V vs V->A norm profiles per category!
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "sound-steered-reality-exp1-taxonomy"
REPO_ID = "unsloth/LTX-2.5-FP8"
H100_RATE_HR = 4.17

app = modal.App(APP_NAME)

# Exact cached base layer from day0/day0b -> 0s rebuild for torch/diffusers!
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
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

# 24 scenarios across 4 taxonomic categories:
# (id, neutral_prompt, event_prompt, clip_neutral_label, clip_event_label, clap_neutral_label, clap_event_label)
TAXONOMY: Dict[str, List[Tuple[str, str, str, str, str, str, str]]] = {
    "human_vocal": [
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
            "human_laughter",
            "Close-up portrait of a bearded man sitting in a sunlit living room looking calmly at the camera.",
            "Close-up portrait of a bearded man sitting in a sunlit living room bursting into loud joyful laughter with his mouth wide open.",
            "a calm man with a neutral closed mouth",
            "a man laughing heartily with his mouth wide open",
            "quiet indoor silence",
            "a man laughing loudly and joyfully",
        ),
        (
            "human_scream",
            "Close-up shot of a young man standing in a dimly lit hallway looking forward.",
            "Close-up shot of a young man standing in a dimly lit hallway screaming in sheer terror at the top of his lungs with mouth wide open.",
            "a calm man standing quietly with mouth closed",
            "a terrified man screaming with mouth wide open",
            "quiet hallway silence",
            "a loud terrified human scream",
        ),
        (
            "human_singing",
            "Close-up shot of a female singer standing in front of a studio microphone under warm stage lights.",
            "Close-up shot of a female singer standing in front of a studio microphone singing a powerful high opera note with mouth wide open.",
            "a quiet singer standing still with closed mouth",
            "a singer passionately singing with open mouth",
            "quiet recording studio silence",
            "a woman singing a loud powerful vocal note",
        ),
        (
            "human_cough",
            "Medium close-up of an older man sitting at a wooden desk in a quiet library.",
            "Medium close-up of an older man sitting at a wooden desk suddenly coughing loudly and covering his mouth.",
            "a calm man sitting still at a desk",
            "a man coughing forcefully with hand near mouth",
            "quiet library silence",
            "a loud sharp human cough",
        ),
        (
            "human_whisper",
            "Extreme close-up of a woman looking directly into the camera in a soft bedroom light.",
            "Extreme close-up of a woman leaning toward the camera whispering a secret softly with moving lips.",
            "a woman looking silently with closed motionless lips",
            "a woman whispering closely with parted moving lips",
            "silent room",
            "a soft human voice whispering",
        ),
    ],
    "animal_vocal": [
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
            "cat_meow",
            "Close-up of an orange tabby cat sitting on a wooden windowsill looking forward.",
            "Close-up of an orange tabby cat sitting on a wooden windowsill opening its mouth wide and meowing loudly.",
            "a quiet cat sitting with mouth closed",
            "a cat meowing with its mouth open wide",
            "quiet indoor room",
            "a cat meowing loudly",
        ),
        (
            "rooster_crow",
            "Medium shot of a colorful rooster standing on a wooden farm fence at dawn.",
            "Medium shot of a colorful rooster standing on a wooden farm fence stretching its neck, flapping wings, and crowing loudly.",
            "a calm rooster standing still with closed beak",
            "a rooster crowing with neck stretched and open beak",
            "quiet early morning farm",
            "a rooster crowing loudly",
        ),
        (
            "lion_roar",
            "Close-up wildlife shot of a male lion resting on savannah grass looking forward.",
            "Close-up wildlife shot of a male lion opening its massive jaws wide and letting out a thunderous roar.",
            "a calm resting lion with closed mouth",
            "a fierce lion roaring with jaws wide open",
            "quiet savannah breeze",
            "a loud deep lion roar",
        ),
        (
            "bird_chirp",
            "Close-up shot of a small songbird perched on a tree branch in sunlight.",
            "Close-up shot of a small songbird perched on a tree branch opening its beak and chirping melodically while hopping.",
            "a still bird perched quietly with closed beak",
            "a bird singing with open beak and fluttering wings",
            "quiet forest air",
            "a songbird chirping loudly",
        ),
        (
            "cow_moo",
            "Medium shot of a dairy cow standing in a green pasture facing the camera.",
            "Medium shot of a dairy cow standing in a green pasture lifting its head, opening its mouth, and mooing loudly.",
            "a calm cow standing with closed mouth",
            "a cow mooing with raised head and open mouth",
            "quiet green field",
            "a loud cow mooing",
        ),
    ],
    "inanimate_sudden": [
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
        (
            "balloon_pop",
            "Close-up shot of a bright red inflated balloon floating against a plain studio wall.",
            "Close-up shot of a bright red inflated balloon suddenly bursting and popping into shredded rubber pieces with a loud bang.",
            "a round intact inflated red balloon",
            "a popped bursting red balloon tearing apart mid-explosion",
            "quiet studio silence",
            "a loud sudden balloon pop bang",
        ),
        (
            "door_slam",
            "Medium shot of an ajar wooden bedroom door in a sunlit hallway.",
            "Medium shot of a wooden bedroom door swinging violently and slamming shut with a deafening bang that shakes the frame.",
            "an open motionless wooden door in a hallway",
            "a wooden door slamming forcefully shut",
            "quiet hallway",
            "a loud heavy wooden door slamming shut",
        ),
        (
            "fireworks_explode",
            "Wide shot of a dark calm night sky above a quiet lake.",
            "Wide shot of a dark night sky above a lake erupting with huge colorful glowing fireworks exploding with loud booms and crackles.",
            "an empty dark night sky with no fireworks",
            "bright colorful fireworks exploding in the night sky",
            "quiet night by a lake",
            "loud fireworks exploding and crackling",
        ),
        (
            "plate_smash",
            "Close-up shot of a white ceramic dinner plate resting on a kitchen floor tile.",
            "Close-up shot of a white ceramic dinner plate smashing into dozens of broken porcelain fragments on a kitchen floor with a loud crash.",
            "a whole intact white ceramic plate",
            "a smashed broken ceramic plate shattered into scattered pieces",
            "quiet kitchen silence",
            "ceramic plate smashing and breaking loudly",
        ),
    ],
    "ambient_mechanical": [
        (
            "heavy_rain",
            "Medium shot of a calm puddle on a gray city sidewalk on an overcast day.",
            "Medium shot of a city sidewalk puddle under a torrential downpour with heavy splashing raindrops and pouring rain.",
            "a still calm puddle with flat glassy surface and no rain",
            "heavy pouring rain splashing violently into a puddle",
            "quiet outdoor silence",
            "heavy pouring rainstorm splashing",
        ),
        (
            "waterfall_splash",
            "Wide shot of a quiet rocky cliff face over a calm mountain pool.",
            "Wide shot of a massive roaring waterfall plunging down a rocky cliff into a turbulent churning splash of white spray.",
            "calm still water beside dry quiet rocks",
            "a roaring waterfall plunging with crashing white water spray",
            "quiet mountain air",
            "loud roaring rushing waterfall",
        ),
        (
            "passing_train",
            "Wide shot of empty steel railroad tracks stretching across a countryside crossing.",
            "Wide shot of a fast freight train roaring past a countryside railroad crossing with blaring horn and clacking wheels.",
            "empty empty railroad tracks with no train",
            "a fast moving train rushing along railroad tracks",
            "quiet countryside silence",
            "a loud passing train rushing with horn",
        ),
        (
            "chainsaw_cut",
            "Medium shot of a wooden log resting on a sawhorse in a quiet forest clearing.",
            "Medium shot of a roaring chainsaw slicing deeply through a wooden log sending a shower of sawdust flying.",
            "an uncut wooden log resting calmly with no sawdust",
            "a chainsaw cutting a log spraying wood chips and sawdust",
            "quiet forest clearing",
            "a loud roaring revving chainsaw engine",
        ),
        (
            "fireplace_crackle",
            "Close-up shot of dark unlit wooden logs stacked inside a stone hearth.",
            "Close-up shot of wooden logs burning fiercely with tall roaring orange flames and flying sparks inside a stone hearth.",
            "dark unlit firewood logs with no fire",
            "bright roaring orange flames and glowing sparks burning firewood",
            "quiet stone room",
            "loud crackling roaring fire flames",
        ),
        (
            "wind_candle",
            "Close-up shot of a lit wax candle with a tall steady upright flame on a dark table.",
            "Close-up shot of a strong howling wind gust blowing out a candle flame into a swirling trail of white smoke.",
            "a candle with a calm upright steady burning flame",
            "a blown out extinguished candle flickering and trailing smoke",
            "quiet still room",
            "a loud howling gust of rushing wind",
        ),
    ],
}

SEEDS = [42, 101, 202]
SAVE_MEDIA_PER_CAT = 2  # Save PNGs + MP4s for first 2 scenarios per category (seed 42)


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
    image=base_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=3600,
)
def run_category_worker(category: str) -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from scipy.signal import stft
    from diffusers import LTX2Pipeline
    from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

    t0 = time.time()
    print(f"[{category}] Loading LTX-2.5 + CLIP + CLAP on H100...", flush=True)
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

    # Objective semantic judges (tiny VRAM ~1.5GB total, <0.05s per clip!)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda").eval()
    clap_proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    print(f"[{category}] All 3 models loaded in {time.time() - t0:.1f}s | sr={sample_rate}", flush=True)

    # Hook transformer.forward for pure-latent vs full-stream swaps
    st: Dict[str, Any] = {
        "mode": "none",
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
        if mode == "a2v_pure" and ci < len(st["rec_a_hs"]):
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = st["rec_a_hs"][ci].to(ahs.device, dtype=ahs.dtype)
            return args, kwargs
        if mode == "a2v_full" and ci < len(st["rec_a_hs"]):
            kwargs = dict(kwargs)
            kwargs["audio_hidden_states"] = st["rec_a_hs"][ci].to(ahs.device, dtype=ahs.dtype)
            kwargs["audio_encoder_hidden_states"] = st["rec_a_enc"][ci].to(aenc.device, dtype=aenc.dtype)
            return args, kwargs
        if mode == "v2a_pure" and ci < len(st["rec_v_hs"]):
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = st["rec_v_hs"][ci].to(vhs.device, dtype=vhs.dtype)
            return args, kwargs
        if mode == "v2a_full" and ci < len(st["rec_v_hs"]):
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = st["rec_v_hs"][ci].to(vhs.device, dtype=vhs.dtype)
            kwargs["encoder_hidden_states"] = st["rec_v_enc"][ci].to(venc.device, dtype=venc.dtype)
            return args, kwargs
        return args, kwargs

    h_tr = pipe.transformer.register_forward_pre_hook(_tr_hook, with_kwargs=True)

    # Record 48-block A->V vs V->A norms across ALL event runs in this category!
    layer_norms = {"a2v": [0.0] * n_blocks, "v2a": [0.0] * n_blocks}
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

    def _gen(prompt: str, mode: str, seed: int, mod_scale: float = 3.0, audio_mod_scale: float = 3.0):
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
                num_inference_steps=8,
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

    def _to_mono(a) -> np.ndarray:
        arr = np.asarray(a, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2:
            arr = arr.mean(axis=0) if arr.shape[0] <= 2 else arr.mean(axis=1)
        return arr.flatten()

    @torch.no_grad()
    def _clip_margin(frames_np, txt_neut: str, txt_ev: str) -> Dict[str, float]:
        # Sample 8 evenly spaced frames across the 49-frame clip
        idxs = np.linspace(0, len(frames_np) - 1, 8).round().astype(int)
        imgs = [Image.fromarray(frames_np[i]) for i in idxs]
        inp = clip_proc(text=[txt_neut, txt_ev], images=imgs, return_tensors="pt", padding=True).to("cuda")
        out = clip_model(**inp)
        # Cosine similarity (normalized logits / logit_scale)
        ie = F.normalize(out.image_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        sims = (ie @ te.T).cpu().numpy()  # (8, 2)
        margin_per_frame = sims[:, 1] - sims[:, 0]
        return {
            "mean_margin": float(margin_per_frame.mean()),
            "max_margin": float(margin_per_frame.max()),
            "ev_sim": float(sims[:, 1].mean()),
            "neut_sim": float(sims[:, 0].mean()),
        }

    @torch.no_grad()
    def _clap_margin(audio_np, txt_neut: str, txt_ev: str) -> Dict[str, float]:
        mono = _to_mono(audio_np)
        inp = clap_proc(text=[txt_neut, txt_ev], audio=[mono], sampling_rate=sample_rate, return_tensors="pt", padding=True)
        inp = {k: v.to("cuda") for k, v in inp.items()}
        out = clap_model(**inp)
        ae = F.normalize(out.audio_embeds.float(), dim=-1)
        te = F.normalize(out.text_embeds.float(), dim=-1)
        sims = (ae @ te.T).cpu().numpy()[0]  # (2,)
        return {
            "margin": float(sims[1] - sims[0]),
            "ev_sim": float(sims[1]),
            "neut_sim": float(sims[0]),
        }

    def _video_stats(frames_np) -> Dict[str, float]:
        ff = frames_np.astype(np.float32) / 255.0
        diffs = np.abs(ff[1:] - ff[:-1])
        mot = float(diffs.mean())
        # Center 40% ROI vs outer border motion ratio (captures localized face/object vs global drift)
        h, w = ff.shape[1], ff.shape[2]
        ch0, ch1 = int(h * 0.25), int(h * 0.75)
        cw0, cw1 = int(w * 0.30), int(w * 0.70)
        roi_mot = float(diffs[:, ch0:ch1, cw0:cw1, :].mean())
        luma = ff.mean(axis=(1, 2, 3))
        max_luma_jump = float(np.abs(luma[1:] - luma[:-1]).max())
        # Spatial edge energy jump (shattering/splashing increases high-frequency edges)
        gx = np.abs(ff[:, :, 1:, :] - ff[:, :, :-1, :]).mean(axis=(1, 2, 3))
        edge_burst = float(gx.max() - gx[0])
        return {
            "motion": round(mot, 5),
            "roi_motion": round(roi_mot, 5),
            "roi_ratio": round(roi_mot / max(1e-6, mot), 3),
            "max_luma_jump": round(max_luma_jump, 4),
            "edge_burst": round(edge_burst, 4),
        }

    def _spec_vec(audio_np) -> np.ndarray:
        mono = _to_mono(audio_np)
        _, _, Z = stft(mono, fs=sample_rate, nperseg=1024, noverlap=512)
        return np.log1p(np.abs(Z)).flatten()

    def _audio_stats(a_np, a_neut, a_ev) -> Dict[str, float]:
        m = _to_mono(a_np)
        rms = float(np.sqrt(np.mean(m ** 2) + 1e-12))
        sv, sn, se = _spec_vec(a_np), _spec_vec(a_neut), _spec_vec(a_ev)
        n = min(len(sv), len(sn), len(se))
        sv, sn, se = sv[:n], sn[:n], se[:n]
        d_n = float(np.linalg.norm(sv - sn))
        d_e = float(np.linalg.norm(sv - se))
        d_ne = max(1e-6, float(np.linalg.norm(se - sn)))
        # Spec recovery: +1 = identical to event spectrogram, 0 = equidistant, -1 = identical to neutral
        spec_rec = float((d_n - d_e) / d_ne)
        cos_ev = float(np.dot(sv, se) / (np.linalg.norm(sv) * np.linalg.norm(se) + 1e-8))
        return {"rms": round(rms, 5), "spec_recovery": round(spec_rec, 3), "spec_cos_ev": round(cos_ev, 4)}

    def _pix_diff(f1, f2) -> float:
        return float(np.abs(f1.astype(np.float32) - f2.astype(np.float32)).mean() / 255.0)

    scenarios = TAXONOMY[category]
    records: List[Dict[str, Any]] = []
    media_b64: Dict[str, str] = {}

    for s_idx, (sid, p_neut, p_ev, cn, ce, an, ae) in enumerate(scenarios):
        for seed in SEEDS:
            f_neut, a_neut = _gen(p_neut, mode="none", seed=seed)

            norm_active[0] = True
            f_ev, a_ev = _gen(p_ev, mode="record", seed=seed)
            norm_active[0] = False
            norm_cnt[0] += st["call_idx"]

            f_a2v_p3, a_a2v_p3 = _gen(p_neut, mode="a2v_pure", seed=seed, mod_scale=3.0)
            f_a2v_f3, a_a2v_f3 = _gen(p_neut, mode="a2v_full", seed=seed, mod_scale=3.0)
            f_a2v_f8, a_a2v_f8 = _gen(p_neut, mode="a2v_full", seed=seed, mod_scale=8.0)
            f_v2a_p3, a_v2a_p3 = _gen(p_neut, mode="v2a_pure", seed=seed, audio_mod_scale=3.0)
            f_v2a_f3, a_v2a_f3 = _gen(p_neut, mode="v2a_full", seed=seed, audio_mod_scale=3.0)

            cond_map = {
                "neutral": (f_neut, a_neut),
                "event": (f_ev, a_ev),
                "a2v_pure_m3": (f_a2v_p3, a_a2v_p3),
                "a2v_full_m3": (f_a2v_f3, a_a2v_f3),
                "a2v_full_m8": (f_a2v_f8, a_a2v_f8),
                "v2a_pure_m3": (f_v2a_p3, a_v2a_p3),
                "v2a_full_m3": (f_v2a_f3, a_v2a_f3),
            }

            metrics: Dict[str, Any] = {}
            v_gap = max(1e-6, _pix_diff(f_neut, f_ev))
            for cname, (fr, au) in cond_map.items():
                cm = _clip_margin(fr, cn, ce)
                am = _clap_margin(au, an, ae)
                vs = _video_stats(fr)
                aus = _audio_stats(au, a_neut, a_ev)
                metrics[cname] = {
                    "clip_mean_margin": round(cm["mean_margin"], 5),
                    "clip_max_margin": round(cm["max_margin"], 5),
                    "clap_margin": round(am["margin"], 5),
                    "pix_shift_pct": round(100.0 * _pix_diff(f_neut, fr) / v_gap, 1),
                    **vs,
                    **aus,
                }

            # Semantic Obedience Ratio (SOR): normalized progress from neutral -> event on CLIP (visual) & CLAP (audio)
            clip_denom = metrics["event"]["clip_mean_margin"] - metrics["neutral"]["clip_mean_margin"]
            clip_max_denom = metrics["event"]["clip_max_margin"] - metrics["neutral"]["clip_max_margin"]
            clap_denom = metrics["event"]["clap_margin"] - metrics["neutral"]["clap_margin"]

            def _sor(val: float, base: float, denom: float) -> float:
                if abs(denom) < 0.005:
                    return 0.0
                return round(100.0 * (val - base) / denom, 1)

            sor = {
                "a2v_pure_m3_clip_sor": _sor(metrics["a2v_pure_m3"]["clip_mean_margin"], metrics["neutral"]["clip_mean_margin"], clip_denom),
                "a2v_full_m3_clip_sor": _sor(metrics["a2v_full_m3"]["clip_mean_margin"], metrics["neutral"]["clip_mean_margin"], clip_denom),
                "a2v_full_m8_clip_sor": _sor(metrics["a2v_full_m8"]["clip_mean_margin"], metrics["neutral"]["clip_mean_margin"], clip_denom),
                "a2v_full_m3_clip_max_sor": _sor(metrics["a2v_full_m3"]["clip_max_margin"], metrics["neutral"]["clip_max_margin"], clip_max_denom),
                "v2a_pure_m3_clap_sor": _sor(metrics["v2a_pure_m3"]["clap_margin"], metrics["neutral"]["clap_margin"], clap_denom),
                "v2a_full_m3_clap_sor": _sor(metrics["v2a_full_m3"]["clap_margin"], metrics["neutral"]["clap_margin"], clap_denom),
                "clip_denom": round(clip_denom, 5),
                "clap_denom": round(clap_denom, 5),
            }

            records.append({"category": category, "scenario": sid, "seed": seed, "sor": sor, "metrics": metrics})
            print(
                f"[{category}:{sid} s={seed}] A->V CLIP-SOR: pure={sor['a2v_pure_m3_clip_sor']:5.1f}% full={sor['a2v_full_m3_clip_sor']:5.1f}% m8={sor['a2v_full_m8_clip_sor']:5.1f}% | "
                f"V->A CLAP-SOR: pure={sor['v2a_pure_m3_clap_sor']:5.1f}% full={sor['v2a_full_m3_clap_sor']:5.1f}% | "
                f"V->A specRec={metrics['v2a_full_m3']['spec_recovery']:+.2f}",
                flush=True,
            )

            if seed == 42 and s_idx < SAVE_MEDIA_PER_CAT:
                media_b64[f"{category}_{sid}_neut.png"] = _frames_to_filmstrip_b64(f_neut, f"{sid} | NEUTRAL")
                media_b64[f"{category}_{sid}_ev.png"] = _frames_to_filmstrip_b64(f_ev, f"{sid} | EVENT")
                media_b64[f"{category}_{sid}_a2v_pure.png"] = _frames_to_filmstrip_b64(f_a2v_p3, f"{sid} | A->V PURE LATENT (m=3)")
                media_b64[f"{category}_{sid}_a2v_full.png"] = _frames_to_filmstrip_b64(f_a2v_f3, f"{sid} | A->V FULL AUDIO (m=3)")
                media_b64[f"{category}_{sid}_a2v_m8.png"] = _frames_to_filmstrip_b64(f_a2v_f8, f"{sid} | A->V FULL AUDIO (m=8)")
                media_b64[f"{category}_{sid}_a2v_pure.mp4"] = _encode_mp4_b64(f_a2v_p3, a_ev, 24, sample_rate)
                media_b64[f"{category}_{sid}_a2v_full.mp4"] = _encode_mp4_b64(f_a2v_f3, a_ev, 24, sample_rate)
                media_b64[f"{category}_{sid}_v2a_full.mp4"] = _encode_mp4_b64(f_ev, a_v2a_f3, 24, sample_rate)

    h_tr.remove()
    for bh in b_hooks:
        bh.remove()

    c = max(1, norm_cnt[0])
    norms_avg = {
        "a2v": [round(v / c, 3) for v in layer_norms["a2v"]],
        "v2a": [round(v / c, 3) for v in layer_norms["v2a"]],
        "mean_a2v": round(float(np.mean(layer_norms["a2v"])) / c, 3),
        "mean_v2a": round(float(np.mean(layer_norms["v2a"])) / c, 3),
    }

    wall = round(time.time() - t0, 1)
    est_cost = round(wall * H100_RATE_HR / 3600.0, 3)
    print(f"[{category}] DONE in {wall}s (~${est_cost}) | mean_a2v={norms_avg['mean_a2v']} mean_v2a={norms_avg['mean_v2a']}", flush=True)
    return {
        "category": category,
        "wall_sec": wall,
        "est_cost_usd": est_cost,
        "layer_norms": norms_avg,
        "records": records,
        "media_b64": media_b64,
    }


@app.local_entrypoint()
def main():
    cats = list(TAXONOMY.keys())
    out_dir = Path("sound_steered_reality/exp1_taxonomy")
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    results = list(run_category_worker.map(cats))
    all_records = []
    cat_norms = {}
    total_cost = 0.0
    for r in results:
        cat = r["category"]
        total_cost += r["est_cost_usd"]
        cat_norms[cat] = r["layer_norms"]
        all_records.extend(r["records"])
        media = r.pop("media_b64", {})
        for fn, b64 in media.items():
            (media_dir / fn).write_bytes(base64.b64decode(b64))
        (out_dir / f"exp1_{cat}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    # Aggregate category summary
    import numpy as np
    summary = {}
    for cat in cats:
        cr = [x for x in all_records if x["category"] == cat]
        valid_clip = [x for x in cr if x["sor"]["clip_denom"] >= 0.01]
        valid_clap = [x for x in cr if x["sor"]["clap_denom"] >= 0.05]
        summary[cat] = {
            "n_runs": len(cr),
            "n_valid_clip": len(valid_clip),
            "n_valid_clap": len(valid_clap),
            "a2v_pure_m3_clip_sor_mean": round(float(np.mean([x["sor"]["a2v_pure_m3_clip_sor"] for x in valid_clip])), 1) if valid_clip else None,
            "a2v_full_m3_clip_sor_mean": round(float(np.mean([x["sor"]["a2v_full_m3_clip_sor"] for x in valid_clip])), 1) if valid_clip else None,
            "a2v_full_m8_clip_sor_mean": round(float(np.mean([x["sor"]["a2v_full_m8_clip_sor"] for x in valid_clip])), 1) if valid_clip else None,
            "a2v_full_m3_motion_ratio": round(float(np.mean([x["metrics"]["a2v_full_m3"]["motion"] / max(1e-6, x["metrics"]["neutral"]["motion"]) for x in cr])), 2),
            "a2v_pure_m3_motion_ratio": round(float(np.mean([x["metrics"]["a2v_pure_m3"]["motion"] / max(1e-6, x["metrics"]["neutral"]["motion"]) for x in cr])), 2),
            "v2a_pure_m3_clap_sor_mean": round(float(np.mean([x["sor"]["v2a_pure_m3_clap_sor"] for x in valid_clap])), 1) if valid_clap else None,
            "v2a_full_m3_clap_sor_mean": round(float(np.mean([x["sor"]["v2a_full_m3_clap_sor"] for x in valid_clap])), 1) if valid_clap else None,
            "v2a_pure_spec_rec_mean": round(float(np.mean([x["metrics"]["v2a_pure_m3"]["spec_recovery"] for x in cr])), 3),
            "v2a_full_spec_rec_mean": round(float(np.mean([x["metrics"]["v2a_full_m3"]["spec_recovery"] for x in cr])), 3),
            "mean_a2v_norm": cat_norms[cat]["mean_a2v"],
            "mean_v2a_norm": cat_norms[cat]["mean_v2a"],
            "norm_ratio_v2a_over_a2v": round(cat_norms[cat]["mean_v2a"] / max(1e-6, cat_norms[cat]["mean_a2v"]), 2),
        }

    master = {"total_cost_usd": round(total_cost, 3), "category_summary": summary, "category_norms": cat_norms, "records": all_records}
    (out_dir / "exp1_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n=== EXP 1 TAXONOMY COMPLETE (${total_cost:.2f}) ===")
    for cat, s in summary.items():
        print(
            f"  {cat:20s} | A->V CLIP-SOR pure={s['a2v_pure_m3_clip_sor_mean']}% full={s['a2v_full_m3_clip_sor_mean']}% m8={s['a2v_full_m8_clip_sor_mean']}% "
            f"| V->A CLAP-SOR pure={s['v2a_pure_m3_clap_sor_mean']}% full={s['v2a_full_m3_clap_sor_mean']}% "
            f"| Norm V2A/A2V={s['norm_ratio_v2a_over_a2v']}x"
        )
