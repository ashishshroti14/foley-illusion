import json
import statistics
from collections import defaultdict
from pathlib import Path

out_dir = Path("sound_steered_reality/exp1_taxonomy")
cats = ["human_vocal", "animal_vocal", "inanimate_sudden", "ambient_mechanical"]
all_records, cat_norms = [], {}
total_cost = 0.0
for cat in cats:
    r = json.loads((out_dir / f"exp1_{cat}.json").read_text(encoding="utf-8"))
    total_cost += r["est_cost_usd"]
    cat_norms[cat] = r["layer_norms"]
    all_records.extend(r["records"])


def avg(xs):
    return round(statistics.mean(xs), 1) if xs else None


def med(xs):
    return round(statistics.median(xs), 1) if xs else None


def cap(v):
    return max(-50.0, min(150.0, v))


summary = {}
for cat in cats:
    cr = [x for x in all_records if x["category"] == cat]
    vc = [x for x in cr if x["sor"]["clip_denom"] >= 0.015]
    va = [x for x in cr if x["sor"]["clap_denom"] >= 0.05]
    summary[cat] = {
        "n_runs": len(cr),
        "n_valid_clip": len(vc),
        "n_valid_clap": len(va),
        "a2v_pure_m3_mean": avg([cap(x["sor"]["a2v_pure_m3_clip_sor"]) for x in vc]),
        "a2v_pure_m3_med": med([x["sor"]["a2v_pure_m3_clip_sor"] for x in vc]),
        "a2v_full_m3_mean": avg([cap(x["sor"]["a2v_full_m3_clip_sor"]) for x in vc]),
        "a2v_full_m3_med": med([x["sor"]["a2v_full_m3_clip_sor"] for x in vc]),
        "a2v_full_m8_mean": avg([cap(x["sor"]["a2v_full_m8_clip_sor"]) for x in vc]),
        "a2v_full_m8_med": med([x["sor"]["a2v_full_m8_clip_sor"] for x in vc]),
        "a2v_full_m3_mot_ratio": round(statistics.mean([x["metrics"]["a2v_full_m3"]["motion"] / max(1e-6, x["metrics"]["neutral"]["motion"]) for x in cr]), 2),
        "a2v_pure_m3_mot_ratio": round(statistics.mean([x["metrics"]["a2v_pure_m3"]["motion"] / max(1e-6, x["metrics"]["neutral"]["motion"]) for x in cr]), 2),
        "v2a_pure_m3_clap_med": med([x["sor"]["v2a_pure_m3_clap_sor"] for x in va]),
        "v2a_full_m3_clap_mean": avg([cap(x["sor"]["v2a_full_m3_clap_sor"]) for x in va]),
        "v2a_full_m3_clap_med": med([x["sor"]["v2a_full_m3_clap_sor"] for x in va]),
        "v2a_pure_spec_rec": round(statistics.mean([x["metrics"]["v2a_pure_m3"]["spec_recovery"] for x in cr]), 3),
        "v2a_full_spec_rec": round(statistics.mean([x["metrics"]["v2a_full_m3"]["spec_recovery"] for x in cr]), 3),
        "mean_a2v_norm": cat_norms[cat]["mean_a2v"],
        "mean_v2a_norm": cat_norms[cat]["mean_v2a"],
        "norm_ratio": round(cat_norms[cat]["mean_v2a"] / max(1e-6, cat_norms[cat]["mean_a2v"]), 2),
    }

master = {
    "total_cost_usd": round(total_cost, 3),
    "category_summary": summary,
    "category_norms": cat_norms,
    "records": all_records,
}
(out_dir / "exp1_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

print(f"EXP 1 MASTER SAVED! Total cost=${total_cost:.2f} | N={len(all_records)} paired runs (504 clips)")
for cat, s in summary.items():
    print(
        f"{cat:19s} (nC={s['n_valid_clip']:2d},nA={s['n_valid_clap']:2d}) | "
        f"A->V CLIP-SOR med: pure={s['a2v_pure_m3_med']:5.1f}% full={s['a2v_full_m3_med']:5.1f}% m8={s['a2v_full_m8_med']:5.1f}% (mot={s['a2v_full_m3_mot_ratio']:.2f}x) | "
        f"V->A CLAP-SOR med: pure={s['v2a_pure_m3_clap_med']:5.1f}% full={s['v2a_full_m3_clap_med']:5.1f}% (spec={s['v2a_full_spec_rec']:+.2f}) | "
        f"Norm V2A/A2V={s['norm_ratio']}x"
    )

print("\n--- PER SCENARIO (median of 3 seeds) ---")
by_s = defaultdict(list)
for x in all_records:
    by_s[(x["category"], x["scenario"])].append(x)
for (cat, sc), rows in by_s.items():
    cd = round(statistics.mean([r["sor"]["clip_denom"] for r in rows]), 3)
    ad = round(statistics.mean([r["sor"]["clap_denom"] for r in rows]), 3)
    ap = med([r["sor"]["a2v_pure_m3_clip_sor"] for r in rows])
    af = med([r["sor"]["a2v_full_m3_clip_sor"] for r in rows])
    a8 = med([r["sor"]["a2v_full_m8_clip_sor"] for r in rows])
    vp = med([r["sor"]["v2a_pure_m3_clap_sor"] for r in rows])
    vf = med([r["sor"]["v2a_full_m3_clap_sor"] for r in rows])
    sr = round(statistics.mean([r["metrics"]["v2a_full_m3"]["spec_recovery"] for r in rows]), 2)
    mr = round(statistics.mean([r["metrics"]["a2v_full_m3"]["motion"] / max(1e-6, r["metrics"]["neutral"]["motion"]) for r in rows]), 2)
    print(
        f"  {cat:18s} | {sc:18s} | dCLIP={cd:+.3f} dCLAP={ad:+.3f} | "
        f"A->V pure={ap:6.1f}% full={af:6.1f}% m8={a8:6.1f}% (mot={mr:.2f}x) | "
        f"V->A pure={vp:5.1f}% full={vf:6.1f}% (spec={sr:+.2f})"
    )

print("\nMedia files:", sorted([p.name for p in (out_dir / "media").glob("*.png")]))
