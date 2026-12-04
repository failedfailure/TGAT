"""Compute exact apples-to-apples paper numbers for Qwen3-0.6B, SmolLM2-360M, and OLMo-2-1B."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

from tgat_phase1.data import read_json


SEEDS = (42, 43, 44)


def _read_ds_full(path, metric="raw_accuracy"):
    with path.open(newline="", encoding="utf-8") as f:
        return {
            f"{r['dataset']}:{r['lang']}": 100.0 * float(r[metric])
            for r in csv.DictReader(f)
            if r["subset"] == "full" and r["phenomenon"] == "all"
        }


def _strict_local_metrics(root, panel, arm="G4-morph"):
    """Match main.tex exact definition: strict +->- losses among initially A-correct stable pairs."""
    tot_a_ok_t, tot_t_loss, tot_t_gain = 0, 0, 0
    per_seed_t = []
    tot_a_ok_tp, tot_tp_t_loss, tot_tp_p_loss = 0, 0, 0
    tot_fix_a_ok_tp, tot_fix_t_loss, tot_fix_p_loss = 0, 0, 0
    fix_t_samedir, fix_p_samedir, fix_n = 0, 0, 0
    fix_t_sum, fix_t_diff, fix_p_sum, fix_p_diff = [], [], [], []
    # Also track primary-layout seed 42 breakdown (A/T/O/F)
    s42_primary = None
    # Track persistent items reversing in all 3 seeds (both layouts)
    seed_flip_ids = []

    for s in SEEDS:
        p = root / f"local-intervention/{panel}/{arm}-seed-{s}/scores.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
        s_ok, s_loss = 0, 0
        s_flips = set()
        if s == 42:
            prim = {r: {"correct": 0, "loss": 0, "gain": 0} for r in ("A", "T", "O", "F")}
            for row in rows:
                a_pos = row["a_margin"] > 0
                for rt in ("A", "T", "O", "F"):
                    rt_pos = row[f"{rt.lower()}_margin"] > 0
                    if rt_pos:
                        prim[rt]["correct"] += 1
                    if a_pos and not rt_pos:
                        prim[rt]["loss"] += 1
                    if (not a_pos) and rt_pos:
                        prim[rt]["gain"] += 1
            s42_primary = {"n": len(rows), "routes": prim}

        for row in rows:
            st = row["stable_routes"]
            a_ok = st.get("A") and row["a_margin"] > 0 and row["alternate_margins"]["A"] > 0
            a_bad = st.get("A") and row["a_margin"] < 0 and row["alternate_margins"]["A"] < 0
            t_ok = st.get("T") and row["t_margin"] > 0 and row["alternate_margins"]["T"] > 0
            t_bad = st.get("T") and row["t_margin"] < 0 and row["alternate_margins"]["T"] < 0

            if st.get("A") and st.get("T"):
                if a_ok:
                    s_ok += 1
                    tot_a_ok_t += 1
                    if t_bad:
                        s_loss += 1
                        tot_t_loss += 1
                        s_flips.add(row["id"])
                elif a_bad and t_ok:
                    tot_t_gain += 1

            # Matched T vs P on same observations where A is initially correct (primary layout + stable)
            if "P" in row["alternate_margins"]:
                p_ok = st.get("P") and row["p_margin"] > 0 and row["alternate_margins"]["P"] > 0
                p_bad = st.get("P") and row["p_margin"] < 0 and row["alternate_margins"]["P"] < 0
                tc = row["token_counts"]
                t_fixed = (tc["good"]["T"] == tc["good"]["A"] and tc["bad"]["T"] == tc["bad"]["A"])
                p_fixed = (tc["good"]["P"] == tc["good"]["A"] and tc["bad"]["P"] == tc["bad"]["A"])

                if st.get("A") and st.get("T") and st.get("P") and a_ok:
                    tot_a_ok_tp += 1
                    if t_bad:
                        tot_tp_t_loss += 1
                    if p_bad:
                        tot_tp_p_loss += 1
                    if t_fixed and p_fixed:
                        tot_fix_a_ok_tp += 1
                        if t_bad:
                            tot_fix_t_loss += 1
                        if p_bad:
                            tot_fix_p_loss += 1

                if t_fixed and p_fixed:
                    fix_n += 1
                    for rt, sd_arr, d_arr, is_t in (("T", fix_t_sum, fix_t_diff, True),
                                                    ("P", fix_p_sum, fix_p_diff, False)):
                        dg = row["sentences"]["good"][rt]["logp"] - row["sentences"]["good"]["A"]["logp"]
                        db = row["sentences"]["bad"][rt]["logp"] - row["sentences"]["bad"]["A"]["logp"]
                        sd_arr.append(abs(dg) + abs(db))
                        d_arr.append(abs(dg - db))
                        if (dg > 0 and db > 0) or (dg < 0 and db < 0):
                            if is_t:
                                fix_t_samedir += 1
                            else:
                                fix_p_samedir += 1

        per_seed_t.append((s, s_loss, s_ok))
        seed_flip_ids.append(s_flips)

    if not per_seed_t:
        return None
    persistent = set.intersection(*seed_flip_ids) if len(seed_flip_ids) == 3 else set()
    return {
        "panel": panel,
        "per_seed_A_to_T_strict_loss": per_seed_t,
        "pooled_A_to_T_strict_loss": f"{tot_t_loss}/{tot_a_ok_t} ({100*tot_t_loss/tot_a_ok_t if tot_a_ok_t else 0:.2f}%)",
        "pooled_A_to_T_strict_gain": tot_t_gain,
        "persistent_all3_seeds_count": len(persistent),
        "persistent_all3_seeds_ids": sorted(persistent)[:10],
        "matched_TP_initially_A_correct": f"T={tot_tp_t_loss} vs P={tot_tp_p_loss} / {tot_a_ok_tp}",
        "matched_TP_fixed_count_A_correct": f"T={tot_fix_t_loss} vs P={tot_fix_p_loss} / {tot_fix_a_ok_tp}",
        "fixed_count_all_obs": fix_n,
        "fixed_count_same_dir": {
            "T": f"{100*fix_t_samedir/fix_n:.1f}%" if fix_n else "—",
            "P": f"{100*fix_p_samedir/fix_n:.1f}%" if fix_n else "—",
        },
        "fixed_count_cancellation": {
            "T_sum_abs": round(mean(fix_t_sum), 2) if fix_t_sum else None,
            "T_abs_diff": round(mean(fix_t_diff), 2) if fix_t_diff else None,
            "P_sum_abs": round(mean(fix_p_sum), 2) if fix_p_sum else None,
            "P_abs_diff": round(mean(fix_p_diff), 2) if fix_p_diff else None,
        },
        "seed42_primary": s42_primary,
    }


def main():
    pilot = Path("runs/pilot")
    p2 = Path("runs/phase2")

    # 1. Qwen3-0.6B byte-normalized prior control deltas
    print("=== Qwen3-0.6B Prior Control (Raw & Byte-Normalized) ===")
    for metric in ("raw_accuracy", "byte_accuracy"):
        g2r = [_read_ds_full(pilot / f"downstream/results/G2-langmap-g4-rows-seed-{s}/summary.csv", metric) for s in SEEDS]
        g4m = [_read_ds_full(pilot / f"downstream/results/G4-seed-{s}/summary.csv", metric) for s in SEEDS]
        g4s = [_read_ds_full(p2 / f"qwen3-0.6b-prior-control/G4-shifted-matched/seed-{s}/downstream/summary.csv", metric) for s in SEEDS]
        print(f"  [{metric}]")
        for key in ("blimp:eng_Latn", "multiblimp:eng_Latn", "jblimp:jpn_Jpan", "multiblimp:tur_Latn"):
            d_ms = [a[key] - b[key] for a, b in zip(g4m, g4s)]
            d_s2 = [b[key] - c[key] for b, c in zip(g4s, g2r)]
            print(f"    {key:<20} G2+r={mean(x[key] for x in g2r):.2f}%  G4m={mean(x[key] for x in g4m):.2f}%  "
                  f"G4s={mean(x[key] for x in g4s):.2f}%  | Shifted-G2r={mean(d_s2):+.2f}±{stdev(d_s2):.2f}pp  "
                  f"Morph-Shifted={mean(d_ms):+.2f}±{stdev(d_ms):.2f}pp")

    # 2. SmolLM2-360M (and OLMo-2-1B if available)
    for prof in ("smollm2-360m", "olmo2-1b"):
        root = p2 / prof
        if not (root / "runs/G4-shifted/seed-42/downstream/summary.csv").exists():
            continue
        print(f"\n=== {prof} Downstream (Raw & Byte-Normalized) ===")
        avail_seeds = [s for s in SEEDS if (root / f"runs/G4-shifted/seed-{s}/downstream/summary.csv").exists()]
        for metric in ("raw_accuracy", "byte_accuracy"):
            g1 = [_read_ds_full(root / f"runs/G1/seed-{s}/downstream/summary.csv", metric) for s in avail_seeds]
            g2 = [_read_ds_full(root / f"runs/G2-rows/seed-{s}/downstream/summary.csv", metric) for s in avail_seeds]
            g4m = [_read_ds_full(root / f"runs/G4-morph/seed-{s}/downstream/summary.csv", metric) for s in avail_seeds]
            g4s = [_read_ds_full(root / f"runs/G4-shifted/seed-{s}/downstream/summary.csv", metric) for s in avail_seeds]
            print(f"  [{metric}] (seeds={avail_seeds})")
            for key in ("blimp:eng_Latn", "multiblimp:eng_Latn", "jblimp:jpn_Jpan", "multiblimp:tur_Latn"):
                d_m2 = [a[key] - b[key] for a, b in zip(g4m, g2)]
                d_ms = [a[key] - b[key] for a, b in zip(g4m, g4s)]
                sd_m2 = f"±{stdev(d_m2):.2f}" if len(d_m2) > 1 else ""
                sd_ms = f"±{stdev(d_ms):.2f}" if len(d_ms) > 1 else ""
                print(f"    {key:<20} G1={mean(x[key] for x in g1):.2f}%  G2r={mean(x[key] for x in g2):.2f}%  "
                      f"G4m={mean(x[key] for x in g4m):.2f}%  G4s={mean(x[key] for x in g4s):.2f}%  "
                      f"| M-G2r={mean(d_m2):+.2f}{sd_m2}pp  M-Shifted={mean(d_ms):+.2f}{sd_ms}pp")

        print(f"\n=== {prof} Local Target-Only Intervention (Strict +->- Losses) ===")
        for panel in ("blimp-en", "multiblimp-tr"):
            res = _strict_local_metrics(root, panel)
            if res:
                print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
