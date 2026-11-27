import json
import statistics
from collections import defaultdict
from pathlib import Path

d = Path("sound_steered_reality/exp2_window_wav")
r2a = json.loads((d / "exp2a_window_dose.json").read_text(encoding="utf-8"))
r2b = json.loads((d / "exp2b_realwav_affect.json").read_text(encoding="utf-8"))

print("=== EXP 2A PART 1: 8-STEP DENOISING CRITICAL WINDOW (mean over 2 seeds) ===")
print("timesteps:", r2a.get("recorded_timesteps"))
by_dw = defaultdict(list)
for row in r2a["window_results"]:
    by_dw[(row["domain"], row["window"])].append(row)
for dom in ["speech_lipsync", "dog_bark", "glass_shatter", "lightning_thunder"]:
    print(f"-- Domain: {dom} --")
    for w in ["step0_only", "early_0_2", "mid_3_5", "late_6_7", "first_half_0_3", "first_6_0_5", "all_0_7"]:
        rows = by_dw[(dom, w)]
        a2v = statistics.mean([x["a2v_clip_sor"] for x in rows])
        v2a = statistics.mean([x["v2a_clap_sor"] for x in rows])
        mot = statistics.mean([x["a2v_motion"] / max(1e-6, x["neutral_motion"]) for x in rows])
        rms = statistics.mean([x["v2a_rms"] for x in rows])
        print(f"  {w:15s} | A->V SOR={a2v:6.1f}% (mot={mot:.2f}x) | V->A SOR={v2a:6.1f}% (rms={rms:.4f})")

print("\n=== EXP 2A PART 2: MODALITY SCALE DOSE RESPONSE (0 -> 12) ===")
by_dm = defaultdict(list)
for row in r2a["dose_results"]:
    by_dm[(row["domain"], row["modality_scale"])].append(row)
for dom in ["speech_lipsync", "glass_shatter"]:
    print(f"-- Domain: {dom} --")
    for ms in [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]:
        rows = by_dm[(dom, ms)]
        sor = statistics.mean([x["a2v_clip_sor"] for x in rows])
        mot = statistics.mean([x["motion"] for x in rows])
        qual = statistics.mean([x["quality_clip_margin"] for x in rows])
        print(f"  mod={ms:4.1f} | CLIP-SOR={sor:6.1f}% | mot={mot:.4f} | qual={qual:+.4f}")

print("\n=== EXP 2B PART 1: 4-WAY VOCAL AFFECT STEERING (ZERO TEXT CHANGE) ===")
by_af = defaultdict(list)
for row in r2b["affect_results"]:
    by_af[row["affect"]].append(row)
for af, rows in by_af.items():
    s3 = statistics.mean([x["sor_m3"] for x in rows])
    s6 = statistics.mean([x["sor_m6"] for x in rows])
    m3 = statistics.mean([x["mot_m3"] / max(1e-6, x["mot_neutral"]) for x in rows])
    m6 = statistics.mean([x["mot_m6"] / max(1e-6, x["mot_neutral"]) for x in rows])
    print(f"  {af:22s} | SOR m3={s3:6.1f}% m6={s6:6.1f}% | mot ratio m3={m3:.2f}x m6={m6:.2f}x")

print("\n=== EXP 2B PART 2: ZERO-TEXT REAL EXTERNAL WAV INJECTION ===")
print("avae_cfg:", r2b.get("avae_cfg"))
print("wav_encode_error:", r2b.get("wav_encode_error"))
for row in r2b.get("real_wav_results", []):
    print(f"  {row['tag']:20s} | dCLIP m3={row['delta_clip_m3']:+.4f} m6={row['delta_clip_m6']:+.4f} | mot {row['mot_base']:.4f} -> m3={row['mot_inj_m3']:.4f} m6={row['mot_inj_m6']:.4f}")
print("\nMedia files:", sorted([p.name for p in (d / "media").glob("*.png")]))
