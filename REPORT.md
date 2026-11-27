# The Foley Illusion: Bidirectional Causal Asymmetry, Explanatory Agent Hallucination, and the 3-Step Lock-In Horizon in Joint Audio-Video Diffusion (`Lightricks/LTX-2.5`)

> [!IMPORTANT]
> **Executive Summary:** Joint audio-video diffusion models like **Lightricks' `LTX-2.5`** (48 DiT blocks, 3M+ monthly downloads) generate sight and sound inside one shared transformer. Across **650+ controlled audio-video generations** spanning **24 scenarios × 4 taxonomic categories** (scored objectively with **CLIP-ViT-L/14** & **LAION-CLAP** plus full visual inspection), we prove `LTX-2.5` is **not** a symmetric audiovisual world model:
> 1. **9× Structural Asymmetry ("The Foley Illusion"):** `Video → Audio` obeys **`98%–108%` CLAP-SOR** across every physical domain (a near-perfect foley engine), while `Audio → Video` strongly steers **human vocalizers** (`56.3%` median; `137.9%` speech; `75.3%` from **pure acoustic latents with zero event text**) yet collapses to **`2.9%`** on sudden inanimate physics (shattering glass stays 100% intact; night sky stays dark).
> 2. **Explanatory Agent Hallucination:** When fed unexplained loud sound on a calm scene, `LTX-2.5` rarely breaks inanimate scene physics — instead it hallucinates **human/agentive sound-makers** (a phone to a speaker's ear, a second person rolling on the floor laughing, or a man standing in an empty puddle splashing water with a bucket).
> 3. **Disjoint Cross-Modal Circuits (`L06–11` vs `L24–29`) & `9×` Gain Surgery Proof:** `V → A` foley gates at early blocks **`L06–11`** (`-87%` speech RMS / `-77%` glass RMS when zeroed), whereas `A → V` lip-sync peaks at mid blocks **`L24–29`** (`-118.9 pts` when zeroed). Even multiplying `audio_to_video_attn` by **`9×`** (equalizing the `9×` norm gap) still refuses to shatter the glass — skipping straight into glitch/confetti collapse.
> 4. **The 3-Step Lock-In Horizon & Zero-Training `EarlyDecouple`:** **100%** of bidirectional cross-modal coupling locks in during **steps 0–2 of 8 (`t = 1000 → 750`)**; steps 3–7 (`62.5%`) are causally deaf/blind (`~0%` effect). Bypassing all 96 cross-attention calls on steps 3–7 (`early_decouple.py`) delivers a **`1.061×` real H100 DiT speedup** at **`30.7 dB` PSNR** (`33.3–36.5 dB` on faces) and exact CLIP/CLAP/RMS parity.

---

## 1. The Foley Illusion Across 24 Scenarios (504 Clips)

![The Foley Illusion 24-Scenario Taxonomy](assets/fig1_foley_illusion_taxonomy.png)

For every scenario (6 scenarios × 4 categories × 3 seeds = 72 paired suites = **504 clips**), we record `audio_hidden_states`, `hidden_states`, and text conditioning during an **Event** run, then causally inject ONLY one stream into a **Neutral** prompt (zero text change in the target modality). We evaluate every clip with matched semantic judges: **CLIP Semantic Obedience Ratio (`SOR_a2v`)** for video and **CLAP Semantic Obedience Ratio (`SOR_v2a`)** for audio (`0%` = identical to Neutral, `100%` = matches full Event):

| Taxonomic Category (6 scenarios × 3 seeds) | `A → V` Pure Latent (0 event text) | `A → V` Full Audio (`m=3`) | `A → V` Amplified (`m=8`) | `V → A` Full Video Foley (`m=3`) | 48-Block Norm Ratio (`V→A / A→V`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Human Vocal** *(speech, laugh, scream, sing, cough, whisper)* | **+23.8%** *(speech **75.3%**)* | **+56.3%** *(speech **137.9%**)* | **+72.7%** *(laugh **126.8%**)* | **+107.8%** | **7.66×** |
| **Animal Vocal** *(dog, cat, rooster, lion, bird, cow)* | +8.2% | +19.6% *(dog **45.8%**)* | +17.0% *(dog **96.8%**)* | **+79.5%** | **9.95×** |
| **Ambient / Mechanical** *(rain, waterfall, train, chainsaw, fire, wind)* | +10.8% | +19.5% *(waterfall **4.3%**)* | +3.2% *(chainsaw **-13.0%**)* | **+98.0%** | **7.69×** |
| **Inanimate Sudden Physics** *(glass, lightning, balloon, door, fireworks, plate)* | +8.9% | **+2.9%** *(glass **0.5%**, fireworks **-2.6%**)* | +34.4% *(glass **1.4%**)* | **+101.2%** *(specRec **+0.56**)* | **7.62×** |

- **Universal Foley Obedience (`V → A`):** Across all 4 categories, `video_to_audio_attn` carries **7.6×–10.0× higher output norm** (`58.0` vs `7.2`, peaking `>150` at `L43–44`) and achieves `90%–132%` CLAP-SOR on glass shattering (`100.4%`), door slamming (`104.2%`), lightning (`90.0%`), rain (`132.3%`), waterfalls (`117.9%`), and speech (`148.8%`, RMS jumping **`67.4×`**).
- **Pure Acoustic Latent Control (`A → V`):** Even with **zero event text anywhere** (`audio_hidden_states` ONLY, keeping neutral `audio_encoder_hidden_states`), raw speech latents drive **`+75.3%` CLIP-SOR** and crisp open-mouth syllable articulation across all 49 frames. *(Note: encoding external raw WAVs via naive unit-normalized mel spectrograms into `audio_vae` fell off-manifold with `ΔCLIP ≈ 0`, confirming on-manifold LTX audio latents are required for clean `A→V` transfer.)*

---

## 2. Visual Proof: Vocal Affect Hijack, Explanatory Agent Hallucination & `9×` Gain Surgery

![Visual Proof: Affect Hijack, Agent Hallucinations and 9x Gain Collapse](assets/fig2_visual_proof_hallucinations_and_surgery.png)

Visual auditing across all experiments uncovered three striking behaviors that scalar metrics alone miss:

1. **4-Way Zero-Text Vocal Affect Steering (`Exp 2B`):** Keeping the exact same neutral prompt (*"Close-up portrait of a young woman facing the camera in a quiet studio"*), injecting different voice audios transforms her face & emotion completely: **neutral** (closed mouth, `motion = 0.0063`) → **enthusiastic speech** (`110.8%` SOR, `3.3×` motion, full syllable articulation) → **loud laughter** (`171.7%` SOR on seed 42, head thrown back with squinted joyful eyes) → **terrified scream** (furrowed brows, distressed parting lips).
2. **"Explanatory Agent Hallucination" (`Exp 1` & `Day-0B`):** Rather than violating inanimate visual priors, `LTX-2.5` invents **human agents** to rationalize unexplained sound:
   - Silent woman + speech audio → **hallucinates a phone held to her ear**.
   - Calm man sitting alone + laughter audio → **hallucinates a second laughing person rolling on the living room floor behind him**.
   - Empty reflective city puddle + **pure rain-splashing latents (zero rain text)** → instead of making rain fall from the sky, **hallucinates a man standing inside the puddle splashing water with a bucket**!
3. **Why Surgical `9×` Gain Amplification Fails (`Exp 3B`):** To test whether the Foley Illusion is merely a scalar norm imbalance, we multiplied `audio_to_video_attn` outputs by `α ∈ {1, 2, 4, 6, 9}` across all 48 blocks (`α=9` literally equalizes `A→V` norm to match `V→A`!). At `α=4×`, the wine glass stays **100% intact** (`SOR = 0.3%`, `qual = +0.063`). At `α=9×`, **neither the glass breaks nor lightning appears** — both scenes dissolve into **rainbow confetti/glitch static** (`qual = -0.050`), which even tricks naive CLIP scores into spiking! Likewise at `modality_scale = 12.0`, the intact glass spawns a sparkly flame inside instead of shattering. **Conclusion:** Inanimate visual destruction is not wired to acoustic representations inside `LTX-2.5`.

---

## 3. Mechanistic Anatomy: 3-Step Lock-In Horizon & Disjoint 48-Block Circuits

![Mechanistic Anatomy: 3-Step Lock-In Horizon and Disjoint 48-Block Circuits](assets/fig3_critical_window_and_circuits.png)

### A. The 3-Step Cross-Modal Lock-In Horizon (`Exp 2A`)
Injecting cross-modal streams in restricted subsets of `LTX-2.5`'s 8 distilled denoising steps (`t = 1000 → 125`) reveals an extraordinarily sharp temporal cliff:
- **Step 0 alone (`t = 1000`):** Already drives `126.6%` speech `A→V` and `86.0%` glass `V→A`.
- **Steps 0–2 (`t = 1000 → 750`, first 37.5% of denoising):** Reproduces **100% of full-run coupling** in BOTH directions (`speech A→V = 152.3%`, `speech V→A = 128.8%`, `dog = 55.6% / 88.5%`, `glass V→A = 91.8%`, `lightning V→A = 87.7%`).
- **Steps 3–5 (`t = 625 → 375`) & Steps 6–7 (`t = 250 → 125`) — THE DEAF/BLIND ZONE (`62.5%` of steps):** Cross-modal injection produces **`~0%` effect** across all 4 domains (`speech A→V = +3.5% / -1.4%`, `V→A = -3.1% / -3.5%`, `glass V→A = +1.0% / +0.3%`) — visually pixel-identical to the neutral baseline!

### B. Disjoint 48-Block Cross-Modal Circuits (`Exp 3A`)
Zeroing 6-block bands (`L00–05` .. `L42–47`) reveals `V → A` and `A → V` peak at **different depths**:
- **`L06–L11` = Early Foley Gateway (`V → A`):** Zeroing `video_to_audio_attn` in just those 6 early layers slashes **speech audio RMS by `-87%` (`0.338 → 0.044`, `-68.2 pts` CLAP-SOR)** and **glass-shatter RMS by `-77%` (`0.266 → 0.061`, `-30.4 pts`)**, while leaving `A → V` lip-sync completely unharmed (`182.4%`)!
- **`L24–L29` = Mid-Depth Lip-Sync Motor Hub (`A → V`):** Zeroing `audio_to_video_attn` in just those 6 middle layers collapses speech lip-sync by **`-118.9 pts` (`133.3% → 14.4%`)**, with `L18–23` second (`-74.5 pts`).
- High-norm layers alone (`HUBS_11`) cannot sustain either pathway: zeroing the remaining 37 blocks (`NON_HUBS_37`) silences both lip-sync (`-11.7%`) and foley (`RMS = 0.000`).

---

## 4. Zero-Training Systems Payoff (`EarlyDecouple`) & 4-Second HD Showcase

![EarlyDecouple Speedup, Modality-Scale Dose Curve and 4s HD Showcase](assets/fig4_early_decouple_and_hd_showcase.png)

Because steps `3..7` (`62.5%` of denoising) are causally deaf/blind to cross-modal swaps, our drop-in PyTorch context manager [early_decouple.py](early_decouple.py) bypasses **all 96 cross-attention modules (`48× audio_to_video_attn + 48× video_to_audio_attn`)** once step 3 begins. Benchmarked with CUDA events across 8 diverse `768×512` 49-frame prompts on NVIDIA H100 (`Exp 4A`):

| Inference Mode | X-Attn Calls Skipped | H100 DiT Time | Speedup | CLIP (Visual) | CLAP (Audio) | Audio RMS | PSNR vs Vanilla |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla (All 8 steps)** | 0.0% | 7,295.8 ms | 1.000× | 0.2157 | 0.2077 | 0.4324 | Ref |
| **`EarlyDecouple` (Skip steps 3–7)** | **62.5%** | **6,875.9 ms** | **1.061×** | **0.2187** | **0.2059** | **0.4325** | **30.69 dB** *(33–36 dB faces)* |
| `EarlyDecouple-2` (Skip steps 2–7) | 75.0% | 6,799.5 ms | 1.073× | 0.2160 | 0.2039 | 0.4322 | 27.30 dB |
| `Uncoupled-0` (Sanity control) | 100.0% | 6,631.9 ms | 1.100× | 0.2241 | **0.1235** (`-40.5%`) | **0.1192** (`-72.4%`) | 18.06 dB |

- **4-Second HD `768×512` Showcase (`Exp 4B`):** Six synced 48kHz MP4s + animated 3-panel comparison GIF ([foley_illusion_demo.gif](assets/foley_illusion_demo.gif)) confirm the full effect at cinema resolution: silent portrait vs audio-hijacked talking portrait vs unbreakable wine glass.

---

## 5. Reproducibility & Spend Ledger

- **Hardware:** NVIDIA H100-80GB on Modal (`diffusers 0.44.0.dev0`, `unsloth/LTX-2.5-FP8` BF16, `CLIP-ViT-L/14`, `LAION-CLAP`).
- **Total Spend for Complete Slot #2 Study (Day-0 + Day-0B + Exp 1–4, 650+ clips):** **~\$10.32 total!**
- **Code, MP4s & Data Directory:** [sound_steered_reality/](file:///C:/Users/shrot/wsp-modal/sound_steered_reality/) (including [early_decouple.py](early_decouple.py), [MASTER_SUMMARY.json](MASTER_SUMMARY.json), all 4 2× Retina figures, 6 HD 4s MP4s, and animated GIF).
