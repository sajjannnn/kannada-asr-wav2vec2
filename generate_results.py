"""Generate ASR result figures from saved Hugging Face and decoder metrics.

Run from the repository root:
    python generate_results.py

If train.py logs WER/CER as fractions, add --validation-unit fraction.
If it logs percentages, add --validation-unit percent.
By default validation curves preserve the original logged units.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
COLORS = ["#64748B", "#2563EB", "#0D9488"]
LABELS = ["Greedy", "CTC beam", "Beam + KenLM"]
KEYS = ["greedy", "beam", "beam_lm"]


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-state", type=Path,
                        default=ROOT / "trainer_state.json")
    parser.add_argument("--test-results", type=Path,
                        default=ROOT / "decoding/test_results.json")
    parser.add_argument("--tuning-results", type=Path,
                        default=ROOT / "decoding/tuning_results.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--validation-unit", choices=["logged", "fraction", "percent"],
                        default="logged")
    args = parser.parse_args()

    state = load_json(args.trainer_state)
    test = load_json(args.test_results)
    tuning = load_json(args.tuning_results)
    history = sorted(state["log_history"], key=lambda row: row["step"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#334155",
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.20,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    def save(fig, name):
        path = args.output_dir / name
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("Saved:", path)

    # 1. Training loss: actual logged windows, not a resumed-run aggregate.
    rows = [r for r in history if "loss" in r]
    steps = [r["step"] for r in rows]
    losses = [r["loss"] for r in rows]
    if not losses:
        raise ValueError("No logged training losses found.")
    avg = [mean(losses[max(0, i-9):i+1]) for i in range(len(losses))]
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    ax.plot(steps, losses, color="#93C5FD", linewidth=1, label="Logged loss")
    ax.plot(steps, avg, color=COLORS[1], linewidth=2, label="10-log rolling mean")
    ax.set(title=f"Training loss | {state['global_step']:,} optimizer steps",
           xlabel="Optimizer step", ylabel="CTC loss")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    save(fig, "training_loss.png")

    # 2. Validation trends: don't guess whether Trainer metrics are ratios or %.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    multiplier = 100 if args.validation_unit == "fraction" else 1
    unit = " (%)" if args.validation_unit != "logged" else " (logged units)"
    for ax, key, title, color in zip(
        axes, ["eval_wer", "eval_cer"], ["WER", "CER"], COLORS[1:]
    ):
        entries = [r for r in history if key in r]
        if not entries:
            raise ValueError(f"No {key} values found.")
        ax.plot([r["step"] for r in entries],
                [r[key] * multiplier for r in entries],
                marker="o", color=color, linewidth=2)
        ax.set(title=title, xlabel="Optimizer step", ylabel=title + unit)
        ax.set_ylim(bottom=0)
    fig.suptitle("Validation error rates during training", fontweight="bold", fontsize=15)
    save(fig, "validation_metrics.png")

    # 3 and 4. Decoder comparison, using percentage values already in JSON.
    def decoder_chart(section, title, filename, note):
        result = test[section]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
        for ax, metric in zip(axes, ["wer", "cer"]):
            values = [result[key][metric] for key in KEYS]
            bars = ax.bar(LABELS, values, color=COLORS, width=0.60)
            ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=10)
            ax.set(title=metric.upper(), ylabel="Error rate (%)")
            ax.set_ylim(0, max(values) * 1.24 + 0.1)
            ax.tick_params(axis="x", length=0, labelsize=10)
        fig.suptitle(f"{title} | {result['recordings']:,} recordings\n{note}",
                     fontsize=14, fontweight="semibold")
        save(fig, filename)

    decoder_chart("overall", "Full test set", "test_decoder_comparison.png",
                  f"{test['seen']['recordings']:,} recordings have training-seen transcripts")
    decoder_chart("unseen", "Unseen-transcript test subset",
                  "unseen_transcript_comparison.png",
                  "Small same-corpus subset; not an external benchmark")

    # 5. Validation tuning: compare every configuration, sorted by WER.
    trials = sorted(tuning["all_results"], key=lambda r: (r["wer"], r["cer"]))
    labels = [f"alpha={r['alpha']:g}, beta={r['beta']:g}, beam={r['beam_width']}"
              for r in trials]
    best = tuning["best_config"]
    identity = lambda r: (r["alpha"], r["beta"], r["beam_width"])
    trial_colors = [COLORS[2] if identity(r) == identity(best) else "#94A3B8"
                    for r in trials]
    fig, ax = plt.subplots(figsize=(10, 6.4), layout="constrained")
    bars = ax.barh(labels, [r["wer"] for r in trials], color=trial_colors)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=10)
    ax.invert_yaxis()
    ax.set(title=f"Decoder hyperparameter tuning | {tuning['samples']} validation recordings",
           xlabel="WER (%) — lower is better")
    ax.set_xlim(0, max(r["wer"] for r in trials) * 1.20)
    ax.grid(axis="y", visible=False)
    save(fig, "decoder_tuning.png")

    print(f"\nGenerated 5 figures in {args.output_dir}")


if __name__ == "__main__":
    main()
