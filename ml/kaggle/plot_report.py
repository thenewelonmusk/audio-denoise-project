"""Overnight experiment report: plots + comparison tables from pulled metrics.

Reads ml/runs/overnight/<run_name>/metrics.jsonl (+ result.json, data_audit.json,
eval_per_file.json) and writes ml/runs/overnight/report/ with PNG plots + MD table.

Usage: python plot_report.py [--runs-dir ml/runs/overnight]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_LABELS = {
    "gtcrn_teacher_default": "GTCRN-distilled (E2)",
    "gtcrn_teacher_comb": "GTCRN-distilled+pesq (E3)",
    "gtcrn_clean_default": "GTCRN-scratch (E1)",
    "dtln_clean_default": "DTLN-scratch (E4)",
    "gtcrn_clean_lr1e3": "GTCRN-scratch highLR (E5)",
    "gtcrn_teacher_w24": "GTCRN-distilled-wide (E6)",
    "dtln_teacher_default": "DTLN-distilled (E7)",
}


def load_runs(runs_dir: Path):
    runs = {}
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        metrics = []
        mj = d / "metrics.jsonl"
        if mj.exists():
            for line in mj.read_text().splitlines():
                if line.strip():
                    metrics.append(json.loads(line))
        res = {}
        if (d / "result.json").exists():
            res = json.loads((d / "result.json").read_text())
        per = {}
        if (d / "eval_per_file.json").exists():
            per = json.loads((d / "eval_per_file.json").read_text())
        if metrics or res:
            runs[d.name] = {"metrics": metrics, "result": res, "per_file": per}
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="ml/runs/overnight")
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    out = runs_dir / "report"
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(runs_dir)
    if not runs:
        raise SystemExit(f"no runs found in {runs_dir}")

    # audit + teacher baseline
    audit, teacher = {}, {}
    audit_file = runs_dir / "data_audit.json"
    if audit_file.exists():
        audit = json.loads(audit_file.read_text())
    eval_meta = runs_dir / "eval_pairs_meta.json"
    if eval_meta.exists():
        teacher = json.loads(eval_meta.read_text()).get("teacher_baseline", {})

    # 1. training loss curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, r in runs.items():
        ep = [m["epoch"] for m in r["metrics"]]
        loss = [m["train_loss"] for m in r["metrics"]]
        ax.plot(ep, loss, label=RUN_LABELS.get(name, name))
    ax.set_xlabel("epoch"); ax.set_ylabel("train loss")
    ax.set_title("Training loss curves"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "1_train_loss.png", dpi=130); plt.close(fig)

    # 2. eval SI-SDR curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, r in runs.items():
        ep = [m["epoch"] for m in r["metrics"]]
        enh = [m["eval_si_sdr_enh"] for m in r["metrics"]]
        ax.plot(ep, enh, marker="o", ms=3, label=RUN_LABELS.get(name, name))
    if teacher:
        ax.axhline(teacher.get("si_sdr_teacher", 0), color="red", ls="--",
                   label=f"DFN3 teacher ({teacher.get('si_sdr_teacher', 0):.2f} dB)")
        ax.axhline(teacher.get("si_sdr_noisy", 0), color="gray", ls=":",
                   label=f"noisy ({teacher.get('si_sdr_noisy', 0):.2f} dB)")
    ax.set_xlabel("epoch"); ax.set_ylabel("eval SI-SDR (dB)")
    ax.set_title("Held-out eval SI-SDR per epoch"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "2_eval_si_sdr.png", dpi=130); plt.close(fig)

    # 3. final comparison bars
    fig, ax = plt.subplots(figsize=(9, 5))
    names, vals = [], []
    if teacher:
        names.append("DFN3 (teacher)"); vals.append(teacher.get("si_sdr_teacher", 0))
        names.append("noisy"); vals.append(teacher.get("si_sdr_noisy", 0))
    for name, r in runs.items():
        best = max((m["eval_si_sdr_enh"] for m in r["metrics"]), default=0)
        names.append(RUN_LABELS.get(name, name)); vals.append(best)
    bars = ax.bar(range(len(names)), vals,
                  color=["red", "gray"] + ["steelblue"] * (len(names) - 2))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("best eval SI-SDR (dB)")
    ax.set_title("Best held-out SI-SDR: students vs DFN3 teacher")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(out / "3_final_comparison.png", dpi=130); plt.close(fig)

    # 4. per-file SI-SDR distribution (students vs teacher, from eval_per_file.json)
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_any = False
    for name, r in runs.items():
        per = r.get("per_file")
        if not per:
            continue
        enh_vals = [p["si_sdr_enh"] for p in per]
        noisy_vals = [p["si_sdr_noisy"] for p in per]
        xs = [p["i"] for p in per]
        ax.plot(xs, enh_vals, marker="o", ms=4, label=f"{RUN_LABELS.get(name, name)} enh")
        if not plot_any:
            ax.plot(xs, noisy_vals, ls=":", color="gray", label="noisy input")
            plot_any = True
    if plot_any:
        if teacher:
            ax.axhline(teacher.get("si_sdr_teacher", 0), color="red", ls="--",
                       label=f"DFN3 teacher ({teacher.get('si_sdr_teacher', 0):.2f})")
        ax.set_xlabel("eval pair index"); ax.set_ylabel("SI-SDR (dB)")
        ax.set_title("Per-pair SI-SDR (latest pulled checkpoints)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "4_per_file.png", dpi=130)
    plt.close(fig)

    # 5. markdown report
    lines = ["# Overnight experiment report", ""]
    if audit:
        lines += ["## Data audit", "```json", json.dumps(audit, indent=2), "```", ""]
    if teacher:
        lines += [f"**DFN3 teacher baseline (frozen eval pairs):** noisy "
                  f"{teacher.get('si_sdr_noisy', 0):.2f} dB -> teacher "
                  f"{teacher.get('si_sdr_teacher', 0):.2f} dB", ""]
    lines += ["## Runs", ""]
    for name, r in runs.items():
        res = r["result"]
        best = max((m["eval_si_sdr_enh"] for m in r["metrics"]), default=None)
        lines += [f"### {RUN_LABELS.get(name, name)} (`{name}`)", ""]
        if res:
            lines += [f"- params: {res.get('params_K')}K | epochs: {res.get('epochs_done')} "
                      f"| hours trained: {res.get('hours_trained')} "
                      f"| best eval SI-SDR: {res.get('best_eval_si_sdr')} dB", ""]
        if best is not None:
            lines += [f"- best SI-SDR (from metrics.jsonl): {best:.2f} dB", ""]
    # 6. final comparison table (incl. historical references)
    lines += ["## Comparison table (best held-out SI-SDR, protocol v3)", "",
              "| model | params | best eval SI-SDR (dB) | notes |", "|---|---|---|---|"]
    if teacher:
        lines.append(f"| DFN3 (teacher, pretrained) | 2.2M | {teacher.get('si_sdr_teacher', 0):.2f} | "
                     "fullband 48 kHz, 120-epoch pretrain |")
        lines.append(f"| noisy (no denoising) | - | {teacher.get('si_sdr_noisy', 0):.2f} | reference |")
    for name, r in runs.items():
        res = r["result"]
        best = max((m["eval_si_sdr_enh"] for m in r["metrics"]), default=0)
        p = f"{res.get('params_K')}K" if res else "?"
        note = {"gtcrn_teacher_default": "distilled from DFN3 labels",
                "gtcrn_teacher_comb": "distilled + pesq loss term",
                "gtcrn_clean_default": "scratch, clean targets",
                "dtln_clean_default": "scratch, clean targets"}.get(name, "")
        lines.append(f"| {RUN_LABELS.get(name, name)} | {p} | {best:.2f} | {note} |")
    lines.append("| tiny_unet (historical, paired_v2) | 0.06M | 7.29 | 3-epoch reference |")
    lines += ["", "![eval](2_eval_si_sdr.png)", "", "![comparison](3_final_comparison.png)", "",
              "![per-file](4_per_file.png)", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {out}")
    print("\n".join(l for l in lines if l.startswith("|") or l.startswith("## ")))


if __name__ == "__main__":
    main()
