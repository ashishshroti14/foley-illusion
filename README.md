# The Foley Illusion: Bidirectional Causal Asymmetry, Explanatory Agent Hallucination & the 3-Step Lock-In Horizon in `Lightricks/LTX-2.5`

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **TL;DR:** Joint audio-video diffusion models like **`Lightricks/LTX-2.5`** generate sight and sound inside one shared 48-block transformer — **so can injected sound physically steer video?** Across **650+ controlled audio-video clips** (24 scenarios × 4 taxonomic categories, scored with **CLIP-ViT-L/14** & **LAION-CLAP**), we prove `LTX-2.5` is **not** a symmetric audiovisual world model:
> - **`Video → Audio`** is a ~100%-obedient foley engine (`98%–108%` CLAP-SOR across every domain; `7.6×–10.0×` larger cross-attention norm, gated at **`L06–L11`**).
> - **`Audio → Video`** strongly steers **human vocalizers** (`L24–L29`; `56.3%` median, `137.9%` speech, **`75.3%` from pure acoustic latents with zero event text**), triggers **"Explanatory Agent Hallucinations"** (spawning phones, extra laughing people, or bucket-splashing humans to rationalize unexplained sound), and **refuses to break inanimate physics** (wine glass stays intact even under **`9×` surgical `A→V` gain amplification**).
> - **100% of cross-modal coupling locks in during steps 0–2 of 8 (`t = 1000 → 750`)** — unlocking **`early_decouple.py`**, a zero-training context manager that skips 62.5% of cross-attention calls for a **`1.061×` H100 DiT speedup at `30.7 dB` PSNR and exact CLIP/CLAP parity**.

![The Foley Illusion 4s HD Demo](assets/foley_illusion_demo.gif)

---

## Watch & Hear the 4-Second HD (`768×512`, 48kHz Audio) Showcase MP4s
All three pairs below use the **exact same neutral text prompt** — only the injected audio stream changes:
- **Portrait (Neutral Baseline):** [`media/hd_portrait_neutral.mp4`](media/hd_portrait_neutral.mp4)
- **Portrait + Injected Speech Audio (`A→V` succeeds — woman speaks!):** [`media/hd_portrait_speech_hijack.mp4`](media/hd_portrait_speech_hijack.mp4)
- **Wine Glass (Neutral Baseline):** [`media/hd_glass_neutral.mp4`](media/hd_glass_neutral.mp4)
- **Wine Glass + Shattering Glass Audio (`A→V` fails — glass stays 100% intact!):** [`media/hd_glass_shatter_a2v_hijack.mp4`](media/hd_glass_shatter_a2v_hijack.mp4)
- **Shattering Video + Neutral Audio (`V→A` succeeds — roaring glass-shatter foley!):** [`media/hd_glass_shatter_v2a_foley.mp4`](media/hd_glass_shatter_v2a_foley.mp4)

---

## Visual Summary

![Fig 1 — 24-Scenario Bidirectional Taxonomy & 9x Norm Gap](assets/fig1_foley_illusion_taxonomy.png)
![Fig 2 — 4-Way Vocal Affect, Explanatory Agent Hallucinations & 9x Surgical Gain Collapse](assets/fig2_visual_proof_hallucinations_and_surgery.png)
![Fig 3 — 3-Step Cross-Modal Lock-In Horizon & Disjoint 48-Block Circuits](assets/fig3_critical_window_and_circuits.png)
![Fig 4 — Zero-Training EarlyDecouple Speedup & 4s HD Showcase](assets/fig4_early_decouple_and_hd_showcase.png)

---

## Quickstart (`early_decouple.py`)

Skip all 96 cross-modal attention calls (`48× audio_to_video_attn + 48× video_to_audio_attn`) during steps `3..7` (`-62.5%` cross-modal attention FLOPs, **`1.061×` real H100 DiT speedup**, **`30.7 dB` PSNR**, exact CLIP/CLAP/RMS parity):

```python
import torch
from diffusers import LTX2Pipeline
from early_decouple import early_decouple

pipe = LTX2Pipeline.from_pretrained(
    "unsloth/LTX-2.5-FP8",
    processor=None, prompt_enhancer=None, duration_head=None,
    ignore_patterns=["LTX-2.5-*.safetensors", "samples/*"],
    torch_dtype=torch.bfloat16,
).to("cuda")

with early_decouple(pipe, decouple_after_step=3, num_inference_steps=8):
    out = pipe(prompt="...", height=512, width=768, num_frames=49, num_inference_steps=8, modality_scale=3.0)
```

---

## Honest Limitations
- **External raw WAV injection:** While on-manifold `LTX-2.5` pure `audio_hidden_states` (zero event text) cleanly drives **`75.3%` speech lip-sync**, encoding external raw WAVs with naive unit-normalized mel spectrograms through `pipe.audio_vae` fell off-manifold (`ΔCLIP ≈ 0`), indicating exact internal mel/latent calibration is required for external audio conditioning.
- **Total study compute:** All 650+ clips across Day-0, Day-0B, and Exp 1–4 ran on Modal H100 for **`$10.31` total**.

## Full Report & Reproduction
- Read the complete technical report in [REPORT.md](REPORT.md).
- All Modal scripts are in [`experiments/`](experiments/) and full JSON results in [`results/`](results/).
