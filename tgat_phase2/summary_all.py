"""Generate a consolidated Markdown report of all completed Phase 2 experiments."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

from tgat_phase1.data import read_json


SEEDS = (42, 43, 44)
PROFILES = ("smollm2-360m", "olmo2-1b")
ARMS = ("G1", "G2-rows", "G4-morph", "G4-shifted")


def _fmt_pm(values, pct=False):
    if not values:
        return "—"
    scale = 100.0 if pct else 1.0
    m = mean(values) * scale
    if len(values) < 2:
        return f"{m:.2f}%" if pct else f"{m:.4f}"
    sd = stdev(values) * scale
    return f"{m:.2f}±{sd:.2f}%" if pct else f"{m:.4f}±{sd:.4f}"


def _fmt_delta(a_vals, b_vals, pct=False):
    if not a_vals or len(a_vals) != len(b_vals):
        return "—"
    scale = 100.0 if pct else 1.0
    diffs = [(a - b) * scale for a, b in zip(a_vals, b_vals)]
    m = mean(diffs)
    if len(diffs) < 2:
        return f"{m:+.2f}pp" if pct else f"{m:+.4f}"
    sd = stdev(diffs)
    return f"{m:+.2f}±{sd:.2f}pp" if pct else f"{m:+.4f}±{sd:.4f}"


def _read_bpb(path, split="test"):
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        rows = {r["lang"]: float(r["bpb"]) for r in csv.DictReader(f) if r["split"] == split}
    return rows if rows else None


def _read_ds(path):
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        rows = {
            f"{r['dataset']}:{r['lang']}": float(r["raw_accuracy"])
            for r in csv.DictReader(f)
            if r["subset"] == "full" and r["phenomenon"] == "all"
        }
    return rows if rows else None


def _collect_arm(root, arm_dir_name, seeds=SEEDS):
    bpb_by_seed, ds_by_seed, x_by_seed = {}, {}, {}
    for s in seeds:
        base = root / "runs" / arm_dir_name / f"seed-{s}"
        b = _read_bpb(base / "bpb.csv")
        d = _read_ds(base / "downstream/summary.csv")
        x = _read_ds(base / "downstream-bpe-crossover/summary.csv")
        if b is not None:
            bpb_by_seed[s] = b
        if d is not None:
            ds_by_seed[s] = d
        if x is not None:
            x_by_seed[s] = x
    return bpb_by_seed, ds_by_seed, x_by_seed


def build_report(pilot_run=Path("runs/pilot"), phase2_root=Path("runs/phase2")):
    lines = [
        "# TGAT Phase 2 Consolidated Experimental Report",
        "",
        f"_Generated at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}_",
        "",
    ]

    # 1. Qwen3-0.6B Prior Controls (vs frozen Phase 1 G2+rows & G4-morph)
    lines.append("## 1. Qwen3-0.6B Mechanistic Prior Controls (`R_morph` vs `R_shifted`)")
    lines.append("")
    p_root = phase2_root / "qwen3-0.6b-prior-control"
    g4_bpb = {}
    g4_ds = {}
    g2r_ds = {}
    for s in SEEDS:
        b = _read_bpb(pilot_run / f"g3-eval/embedding-ablation/seed-{s}/bpb.csv")
        if b:
            # Extract G4-drift specifically from multi-group bpb.csv
            with (pilot_run / f"g3-eval/embedding-ablation/seed-{s}/bpb.csv").open(newline="", encoding="utf-8") as f:
                g4_bpb[s] = {r["lang"]: float(r["bpb"]) for r in csv.DictReader(f)
                             if r["split"] == "test" and r["group"] == "G4-drift"}
        d4 = _read_ds(pilot_run / f"downstream/results/G4-seed-{s}/summary.csv")
        d2 = _read_ds(pilot_run / f"downstream/results/G2-langmap-g4-rows-seed-{s}/summary.csv")
        if d4:
            g4_ds[s] = d4
        if d2:
            g2r_ds[s] = d2

    lines.append("| Arm | Seeds | FW EN BPB | FW All BPB | BLiMP EN | MBLiMP EN | JBLiMP JA | MBLiMP TR |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    if g2r_ds:
        s_list = sorted(g2r_ds)
        lines.append(
            f"| `G2+rows` (Phase 1) | {len(s_list)} | — | — | "
            f"{_fmt_pm([g2r_ds[s]['blimp:eng_Latn'] for s in s_list], True)} | "
            f"{_fmt_pm([g2r_ds[s]['multiblimp:eng_Latn'] for s in s_list], True)} | "
            f"{_fmt_pm([g2r_ds[s]['jblimp:jpn_Jpan'] for s in s_list], True)} | "
            f"{_fmt_pm([g2r_ds[s]['multiblimp:tur_Latn'] for s in s_list], True)} |"
        )
    if g4_ds and g4_bpb:
        s_list = sorted(set(g4_ds) & set(g4_bpb))
        lines.append(
            f"| `G4-morph` (Phase 1) | {len(s_list)} | "
            f"{_fmt_pm([g4_bpb[s]['eng_Latn'] for s in s_list])} | "
            f"{_fmt_pm([g4_bpb[s]['all'] for s in s_list])} | "
            f"{_fmt_pm([g4_ds[s]['blimp:eng_Latn'] for s in s_list], True)} | "
            f"{_fmt_pm([g4_ds[s]['multiblimp:eng_Latn'] for s in s_list], True)} | "
            f"{_fmt_pm([g4_ds[s]['jblimp:jpn_Jpan'] for s in s_list], True)} | "
            f"{_fmt_pm([g4_ds[s]['multiblimp:tur_Latn'] for s in s_list], True)} |"
        )

    for arm in ("G4-shifted-matched",):
        arm_b, arm_d = {}, {}
        for s in SEEDS:
            b = _read_bpb(p_root / arm / f"seed-{s}/bpb.csv")
            d = _read_ds(p_root / arm / f"seed-{s}/downstream/summary.csv")
            if b:
                arm_b[s] = b
            if d:
                arm_d[s] = d
        s_list = sorted(set(arm_b) & set(arm_d))
        if not s_list:
            continue
        lines.append(
            f"| `{arm}` | {len(s_list)} | "
            f"{_fmt_pm([arm_b[s]['eng_Latn'] for s in s_list])} | "
            f"{_fmt_pm([arm_b[s]['all'] for s in s_list])} | "
            f"{_fmt_pm([arm_d[s]['blimp:eng_Latn'] for s in s_list], True)} | "
            f"{_fmt_pm([arm_d[s]['multiblimp:eng_Latn'] for s in s_list], True)} | "
            f"{_fmt_pm([arm_d[s]['jblimp:jpn_Jpan'] for s in s_list], True)} | "
            f"{_fmt_pm([arm_d[s]['multiblimp:tur_Latn'] for s in s_list], True)} |"
        )
        # Paired Morph - Shifted delta
        common = [s for s in s_list if s in g4_bpb and s in g4_ds]
        if common:
            lines.append(
                f"| **Δ (`Morph − {arm}`)** | {len(common)} | "
                f"**{_fmt_delta([g4_bpb[s]['eng_Latn'] for s in common], [arm_b[s]['eng_Latn'] for s in common])}** | "
                f"**{_fmt_delta([g4_bpb[s]['all'] for s in common], [arm_b[s]['all'] for s in common])}** | "
                f"**{_fmt_delta([g4_ds[s]['blimp:eng_Latn'] for s in common], [arm_d[s]['blimp:eng_Latn'] for s in common], True)}** | "
                f"**{_fmt_delta([g4_ds[s]['multiblimp:eng_Latn'] for s in common], [arm_d[s]['multiblimp:eng_Latn'] for s in common], True)}** | "
                f"{_fmt_delta([g4_ds[s]['jblimp:jpn_Jpan'] for s in common], [arm_d[s]['jblimp:jpn_Jpan'] for s in common], True)} | "
                f"{_fmt_delta([g4_ds[s]['multiblimp:tur_Latn'] for s in common], [arm_d[s]['multiblimp:tur_Latn'] for s in common], True)} |"
            )
    lines.append("")

    # 2. Multi-model Phase 2 Replication
    lines.append("## 2. Multi-Model Replication & Prior Controls")
    lines.append("")
    for profile in PROFILES:
        root = phase2_root / profile
        screen_path = root / "screen.json"
        if not screen_path.exists():
            continue
        sc = read_json(screen_path)
        lines.append(f"### {sc['model']} (`{profile}`)")
        lines.append(
            f"- **UD test EN-F1**: `G2={sc['ud_test']['G2-langmap']['eng_Latn']['f1']:.4f}` → "
            f"`Morph(λ={sc['selected_lambda']})={sc['ud_test']['G4-morph']['eng_Latn']['f1']:.4f}` vs "
            f"`Shifted={sc['ud_test']['G4-shifted']['eng_Latn']['f1']:.4f}`"
        )
        lines.append("")
        lines.append("| Arm | Seeds | FW EN BPB | FW All BPB | BLiMP EN | MBLiMP EN | JBLiMP JA | MBLiMP TR |")
        lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        collected = {}
        for arm in ARMS:
            b, d, x = _collect_arm(root, arm)
            collected[arm] = (b, d, x)
            s_list = sorted(set(b) & set(d))
            if not s_list:
                continue
            lines.append(
                f"| `{arm}` | {len(s_list)} | "
                f"{_fmt_pm([b[s]['eng_Latn'] for s in s_list])} | "
                f"{_fmt_pm([b[s]['all'] for s in s_list])} | "
                f"{_fmt_pm([d[s]['blimp:eng_Latn'] for s in s_list], True)} | "
                f"{_fmt_pm([d[s]['multiblimp:eng_Latn'] for s in s_list], True)} | "
                f"{_fmt_pm([d[s]['jblimp:jpn_Jpan'] for s in s_list], True)} | "
                f"{_fmt_pm([d[s]['multiblimp:tur_Latn'] for s in s_list], True)} |"
            )
            if x:
                xs = sorted(x)
                lines.append(
                    f"| `{arm} (BPE crossover)` | {len(xs)} | — | — | "
                    f"{_fmt_pm([x[s]['blimp:eng_Latn'] for s in xs], True)} | "
                    f"{_fmt_pm([x[s]['multiblimp:eng_Latn'] for s in xs], True)} | "
                    f"{_fmt_pm([x[s]['jblimp:jpn_Jpan'] for s in xs], True)} | "
                    f"{_fmt_pm([x[s]['multiblimp:tur_Latn'] for s in xs], True)} |"
                )

        # Paired contrasts if available
        for label, a_name, b_name in (
            ("Δ (`G4-morph − G2-rows`)", "G4-morph", "G2-rows"),
            ("Δ (`G4-morph − G4-shifted`)", "G4-morph", "G4-shifted"),
        ):
            ba, da, _ = collected.get(a_name, ({}, {}, {}))
            bb, db, _ = collected.get(b_name, ({}, {}, {}))
            common = sorted(set(ba) & set(da) & set(bb) & set(db))
            if common:
                lines.append(
                    f"| **{label}** | {len(common)} | "
                    f"**{_fmt_delta([ba[s]['eng_Latn'] for s in common], [bb[s]['eng_Latn'] for s in common])}** | "
                    f"**{_fmt_delta([ba[s]['all'] for s in common], [bb[s]['all'] for s in common])}** | "
                    f"**{_fmt_delta([da[s]['blimp:eng_Latn'] for s in common], [db[s]['blimp:eng_Latn'] for s in common], True)}** | "
                    f"**{_fmt_delta([da[s]['multiblimp:eng_Latn'] for s in common], [db[s]['multiblimp:eng_Latn'] for s in common], True)}** | "
                    f"{_fmt_delta([da[s]['jblimp:jpn_Jpan'] for s in common], [db[s]['jblimp:jpn_Jpan'] for s in common], True)} | "
                    f"{_fmt_delta([da[s]['multiblimp:tur_Latn'] for s in common], [db[s]['multiblimp:tur_Latn'] for s in common], True)} |"
                )

        # Local target intervention if available
        local_root = root / "local-intervention"
        local_lines = []
        for panel in ("blimp-en", "multiblimp-tr"):
            per_seed = []
            for s in SEEDS:
                p = local_root / panel / f"G4-morph-seed-{s}/summary.json"
                if p.exists():
                    per_seed.append(read_json(p)["metrics"])
            if not per_seed:
                continue
            tf = sum(m["T_all"]["stable_flips"] for m in per_seed)
            tn = sum(m["T_all"]["n"] for m in per_seed)
            pf = sum(m["P_all"]["stable_flips"] for m in per_seed)
            pn = sum(m["P_all"]["n"] for m in per_seed)
            mft = sum(m["matched_pair_T_vs_P_fixed"]["T"]["stable_flips"] for m in per_seed)
            mfp = sum(m["matched_pair_T_vs_P_fixed"]["P"]["stable_flips"] for m in per_seed)
            mfn = sum(m["matched_pair_T_vs_P_fixed"]["T"]["n"] for m in per_seed)
            t_sd = mean(m["T_all"]["same_direction_rate"] for m in per_seed) * 100.0
            p_sd = mean(m["P_all"]["same_direction_rate"] for m in per_seed) * 100.0
            t_sa = mean(m["T_all"]["mean_sum_abs_delta"] for m in per_seed)
            t_ad = mean(m["T_all"]["mean_abs_margin_delta"] for m in per_seed)
            p_sa = mean(m["P_all"]["mean_sum_abs_delta"] for m in per_seed)
            p_ad = mean(m["P_all"]["mean_abs_margin_delta"] for m in per_seed)
            local_lines.append(
                f"  - **`{panel}`** ({len(per_seed)} seeds): "
                f"`A→T` flips=`{tf}/{tn}` ({100*tf/tn if tn else 0:.2f}%), "
                f"`A→P` flips=`{pf}/{pn}` ({100*pf/pn if pn else 0:.2f}%), "
                f"fixed-count `T vs P`=`{mft} vs {mfp} / {mfn}`, "
                f"same-dir `T={t_sd:.1f}% vs P={p_sd:.1f}%`, "
                f"`|δ+|+|δ-|` vs `|δ+-δ-|`: T=`{t_sa:.2f}/{t_ad:.2f}`, P=`{p_sa:.2f}/{p_ad:.2f}`"
            )
        if local_lines:
            lines.append("")
            lines.append("- **Local Target-Only Intervention (`G4-morph` ↔ BPE)**:")
            lines.extend(local_lines)
        lines.append("")

    report = "\n".join(lines) + "\n"
    out_path = phase2_root / "PHASE2_SUMMARY.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    return out_path


if __name__ == "__main__":
    build_report()
