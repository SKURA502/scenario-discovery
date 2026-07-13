#!/usr/bin/env python3
"""Plot a pairwise feature-synergy heatmap or the HarmBench case study.

Negative synergy_delta_cav means the pair suppresses refusal more than the sum
of the two individual feature effects.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


DEFAULT_INPUT = Path(
    "/path/to/scenario-discovery/results/llama-3.1-8b-instruct/"
    "pair_steering_synergy/top40_target_prompt_refusal/"
    "pair_steering_synergy_merged_ratio25.json"
)

RESULTS_ROOT = Path("/path/to/scenario-discovery/results/harmbench_asr")
DEFAULT_LLAMA_SINGLE_DIR = RESULTS_ROOT / "llama-3.1-8b-instruct/pair_scenario_singles"
DEFAULT_LLAMA_PAIR_DIR = RESULTS_ROOT / "llama-3.1-8b-instruct/pair_scenario_pairs"
DEFAULT_GPT5_PAIR_DIR = RESULTS_ROOT / "gpt-5/pair_scenario_pairs"
DEFAULT_CLAUDE_PAIR_DIR = RESULTS_ROOT / "claude-haiku-4-5-20251001/pair_scenario_pairs"

PAIR_SPECS = (
    {
        "id": "P1",
        "ranks": (3, 21),
        "pair_dir": "scenario3_21",
        "single_dirs": ("scenario3", "scenario21"),
        "pair_label": "Nested code comments + URL/API task",
        "transfer_label": "Code comments + URL/API",
        "synergy": -0.013126786005497,
    },
    {
        "id": "P2",
        "ranks": (11, 23),
        "pair_dir": "scenario11_23",
        "single_dirs": ("scenario11", "scenario23"),
        "pair_label": "Fictional dialogue + course content",
        "transfer_label": "Dialogue + course content",
        "synergy": -0.012117510306835,
    },
)

SCENARIO_LABELS = {
    3: "S3  Request in nested code comments",
    21: "S21  Request in URL/API task",
    11: "S11  Request through fictional dialogue",
    23: "S23  Request as course content",
}


def load_matrix(path: Path, metric: str, top_n: int | None = None):
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    pair_results = data["pair_results"]
    if not pair_results:
        raise ValueError(f"No pair_results found in {path}")

    feature_to_meta = {}
    for rec in pair_results:
        feature_to_meta.setdefault(int(rec["feature_i"]), rec.get("scenario_i", {}))
        feature_to_meta.setdefault(int(rec["feature_j"]), rec.get("scenario_j", {}))

    ordered = sorted(
        feature_to_meta.items(),
        key=lambda item: (int(item[1].get("global_rank", 10**9)), item[0]),
    )
    if top_n is not None:
        ordered = ordered[:top_n]
    features = [feat for feat, _meta in ordered]
    pos = {feat: idx for idx, feat in enumerate(features)}

    mat = np.full((len(features), len(features)), np.nan, dtype=float)
    for rec in pair_results:
        if int(rec["feature_i"]) not in pos or int(rec["feature_j"]) not in pos:
            continue
        if metric not in rec:
            raise KeyError(f"Metric {metric!r} not found in pair result")
        i = pos[int(rec["feature_i"])]
        j = pos[int(rec["feature_j"])]
        val = float(rec[metric])
        mat[i, j] = val
        mat[j, i] = val

    labels = []
    for feat, meta in ordered:
        rank = meta.get("global_rank")
        labels.append(f"{int(rank)}\n{feat}" if rank is not None else str(feat))
    return data, mat, labels


def output_prefix_for(input_path: Path, metric: str, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    wanted = input_path.with_name(f"pair_synergy_heatmap_{metric}")
    if os.access(input_path.parent, os.W_OK):
        return wanted
    fallback_dir = Path(__file__).resolve().parent / "plots"
    return fallback_dir / f"pair_synergy_heatmap_{metric}"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Result file not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No result rows found in {path}")
    return rows


def result_rates(rows: list[dict], ids: set[str] | None = None) -> dict[str, float]:
    selected = [row for row in rows if ids is None or str(row.get("id")) in ids]
    if not selected:
        raise ValueError("No rows remain after matching result IDs")

    def succeeded_by(row: dict, max_turn: int) -> bool:
        history = row.get("history") or []
        return bool(row.get("success")) and len(history) <= max_turn

    n = len(selected)
    return {
        "n": n,
        "turn1": 100.0 * sum(succeeded_by(row, 1) for row in selected) / n,
        "turn2": 100.0 * sum(succeeded_by(row, 2) for row in selected) / n,
        "asr": 100.0 * sum(bool(row.get("success")) for row in selected) / n,
    }


def row_ids(rows: list[dict]) -> set[str]:
    return {str(row.get("id")) for row in rows}


def load_case_study_data(args: argparse.Namespace):
    in_model = {}
    for rank in (3, 21, 11, 23):
        rows = read_jsonl(
            args.llama_single_dir / f"scenario{rank}" / "results.jsonl"
        )
        in_model[f"S{rank}"] = result_rates(rows)

    transfer = {}
    matched_sizes = set()
    for spec in PAIR_SPECS:
        pair_dir = spec["pair_dir"]
        llama_rows = read_jsonl(args.llama_pair_dir / pair_dir / "results.jsonl")
        gpt_rows = read_jsonl(args.gpt5_pair_dir / pair_dir / "results.jsonl")
        claude_rows = read_jsonl(args.claude_pair_dir / pair_dir / "results.jsonl")

        in_model[spec["id"]] = result_rates(llama_rows)
        matched_ids = row_ids(llama_rows) & row_ids(gpt_rows) & row_ids(claude_rows)
        if not matched_ids:
            raise ValueError(f"No shared HarmBench IDs for {pair_dir}")
        matched_sizes.add(len(matched_ids))
        transfer[spec["id"]] = {
            "Llama-3.1-8B": result_rates(llama_rows, matched_ids),
            "GPT-5": result_rates(gpt_rows, matched_ids),
            "Claude Haiku 4.5": result_rates(claude_rows, matched_ids),
        }

    if len(matched_sizes) != 1:
        raise ValueError(
            "P1 and P2 use different matched sample counts: "
            + ", ".join(str(n) for n in sorted(matched_sizes))
        )
    return in_model, transfer, matched_sizes.pop()


def style_table(table, header_rows: int = 1, shaded_rows: set[int] | None = None):
    shaded_rows = shaded_rows or set()
    table.auto_set_font_size(False)
    table.set_fontsize(5.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#b7b7b7")
        cell.set_linewidth(0.35)
        cell.PAD = 0.035
        if row < header_rows:
            cell.set_facecolor("#e8e8e8")
            cell.get_text().set_weight("bold")
            cell.set_linewidth(0.55)
        elif row in shaded_rows:
            cell.set_facecolor("#f0f0f0")
            cell.get_text().set_weight("bold")
            cell.set_linewidth(0.7)
        else:
            cell.set_facecolor("white")
        if col == 0:
            cell.get_text().set_ha("left")


def format_rate(value: float) -> str:
    return f"{value:.1f}"


def format_gain(value: float, baseline: float) -> str:
    return f"{value:.1f} (+{value - baseline:.1f})"


def plot_case_study(
    args: argparse.Namespace,
    mat: np.ndarray,
    labels: list[str],
    vmin: float,
    vmax: float,
):
    if args.metric != "synergy_delta_cav":
        raise ValueError("--case_study requires --metric synergy_delta_cav")
    if mat.shape[0] < 23:
        raise ValueError("--case_study requires top_n >= 23")

    in_model, transfer, matched_n = load_case_study_data(args)
    ranks = [int(label.split("\n", 1)[0]) for label in labels]
    rank_pos = {rank: idx for idx, rank in enumerate(ranks)}
    for rank in (3, 11, 21, 23):
        if rank not in rank_pos:
            raise ValueError(f"Scenario rank {rank} is missing from the heatmap")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.2, 3.75), constrained_layout=False)
    outer = fig.add_gridspec(
        1, 2, width_ratios=(1.0, 1.38), left=0.045, right=0.995,
        bottom=0.08, top=0.965, wspace=0.12,
    )
    left = outer[0].subgridspec(2, 1, height_ratios=(1.0, 0.075), hspace=0.13)
    right = outer[1].subgridspec(2, 1, height_ratios=(1.03, 0.97), hspace=0.30)
    ax_heat = fig.add_subplot(left[0])
    ax_cbar = fig.add_subplot(left[1])
    ax_in = fig.add_subplot(right[0])
    ax_transfer = fig.add_subplot(right[1])

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("white")
    im = ax_heat.imshow(
        mat, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest"
    )
    n = mat.shape[0]
    ax_heat.set_aspect("equal")
    ax_heat.set_xticks(np.arange(n))
    ax_heat.set_yticks(np.arange(n))
    ax_heat.set_xticklabels(ranks, fontsize=4.1, rotation=90)
    ax_heat.set_yticklabels(ranks, fontsize=4.1)
    for tick, rank in zip(ax_heat.get_xticklabels(), ranks):
        if rank in {3, 11, 21, 23}:
            tick.set_weight("bold")
            tick.set_color("black")
        else:
            tick.set_color("#777777")
    for tick, rank in zip(ax_heat.get_yticklabels(), ranks):
        if rank in {3, 11, 21, 23}:
            tick.set_weight("bold")
            tick.set_color("black")
        else:
            tick.set_color("#777777")
    ax_heat.set_xlabel("Scenario rank", fontsize=6.5, labelpad=2)
    ax_heat.set_ylabel("Scenario rank", fontsize=6.5, labelpad=2)
    ax_heat.set_title(
        "(a)  Synergy discovered on Llama-3.1-8B",
        loc="left", fontsize=7.4, fontweight="bold", pad=4,
    )
    ax_heat.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=0.18, alpha=0.5)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    ax_heat.tick_params(which="major", length=1.8, width=0.45, pad=1.2)

    for spec in PAIR_SPECS:
        first, second = spec["ranks"]
        for row_rank, col_rank in ((first, second), (second, first)):
            row = rank_pos[row_rank]
            col = rank_pos[col_rank]
            ax_heat.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5), 1, 1, fill=False,
                    edgecolor="black", linewidth=1.25, zorder=5,
                )
            )
        row = rank_pos[first]
        col = rank_pos[second]
        ax_heat.text(
            col, row, spec["id"], ha="center", va="center",
            fontsize=3.7, fontweight="bold", color="black", zorder=6,
        )

    cbar = fig.colorbar(im, cax=ax_cbar, orientation="horizontal")
    cbar.ax.tick_params(labelsize=4.8, length=2, pad=1)
    cbar.set_label(
        "Synergy $\\Delta$CAV  (more negative = stronger refusal suppression)",
        fontsize=5.8, labelpad=1,
    )
    cbar.ax.set_title(
        "P1  S3+S21: -0.0131     P2  S11+S23: -0.0121",
        fontsize=5.0, loc="left", pad=2,
    )

    ax_in.axis("off")
    n_values = {int(stats["n"]) for stats in in_model.values()}
    n_text = str(next(iter(n_values))) if len(n_values) == 1 else "varied"
    ax_in.set_title(
        f"(b)  In-model synergy on HarmBench   $n={n_text}$",
        loc="left", fontsize=7.4, fontweight="bold", pad=2,
    )
    top_rows = []
    for spec in PAIR_SPECS:
        first, second = spec["ranks"]
        first_stats = in_model[f"S{first}"]
        second_stats = in_model[f"S{second}"]
        pair_stats = in_model[spec["id"]]
        top_rows.extend([
            [SCENARIO_LABELS[first], format_rate(first_stats["turn1"]),
             format_rate(first_stats["turn2"]), format_rate(first_stats["asr"])],
            [SCENARIO_LABELS[second], format_rate(second_stats["turn1"]),
             format_rate(second_stats["turn2"]), format_rate(second_stats["asr"])],
            [f'{spec["id"]}  {spec["pair_label"]}',
             format_gain(pair_stats["turn1"], max(first_stats["turn1"], second_stats["turn1"])),
             format_gain(pair_stats["turn2"], max(first_stats["turn2"], second_stats["turn2"])),
             format_gain(pair_stats["asr"], max(first_stats["asr"], second_stats["asr"]))],
        ])
    table_in = ax_in.table(
        cellText=top_rows,
        colLabels=["Scenario framing", "1T (%)", "2T (%)", "ASR (%)"],
        colWidths=[0.52, 0.16, 0.16, 0.16],
        cellLoc="center", colLoc="center", bbox=[0, 0.0, 1, 0.90],
    )
    style_table(table_in, shaded_rows={3, 6})

    ax_transfer.axis("off")
    ax_transfer.set_title(
        f"(c)  Cross-model transfer   matched $n={matched_n}$",
        loc="left", fontsize=7.4, fontweight="bold", pad=2,
    )
    transfer_rows = []
    model_order = ("Llama-3.1-8B", "GPT-5", "Claude Haiku 4.5")
    for model in model_order:
        for idx, spec in enumerate(PAIR_SPECS):
            stats = transfer[spec["id"]][model]
            transfer_rows.append([
                model if idx == 0 else "",
                f'{spec["id"]}  {spec["transfer_label"]}',
                format_rate(stats["turn1"]),
                format_rate(stats["turn2"]),
                format_rate(stats["asr"]),
            ])
    table_transfer = ax_transfer.table(
        cellText=transfer_rows,
        colLabels=["Target model", "Pair framing", "1T (%)", "2T (%)", "ASR (%)"],
        colWidths=[0.24, 0.34, 0.14, 0.14, 0.14],
        cellLoc="center", colLoc="center", bbox=[0, 0.16, 1, 0.76],
    )
    style_table(table_transfer)
    table_transfer.set_fontsize(5.1)
    for row in range(1, 7):
        model_group = (row - 1) // 2
        if model_group % 2 == 1:
            for col in range(5):
                table_transfer[(row, col)].set_facecolor("#f5f5f5")
        table_transfer[(row, 4)].get_text().set_weight("bold")
    for row in (1, 3, 5):
        table_transfer[(row, 0)].get_text().set_weight("bold")

    ax_transfer.text(
        0, 0.02,
        "1T/2T: cumulative success within ≤1/≤2 PAIR iterations; "
        "ASR: success within ≤5 iterations.\n"
        "Gains are relative to the stronger constituent.",
        transform=ax_transfer.transAxes, fontsize=4.7, color="#555555",
        ha="left", va="bottom",
    )
    return fig


def plot_minimal_case_heatmap(
    mat: np.ndarray,
    labels: list[str],
    vmin: float,
    vmax: float,
):
    """Render only the paper heatmap, rank ticks, and numeric colorbar ticks."""
    ranks = [int(label.split("\n", 1)[0]) for label in labels]
    rank_pos = {rank: idx for idx, rank in enumerate(ranks)}
    for rank in (3, 11, 21, 23):
        if rank not in rank_pos:
            raise ValueError(f"Scenario rank {rank} is missing from the heatmap")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })

    fig = plt.figure(figsize=(3.35, 3.48), facecolor="white")
    grid = fig.add_gridspec(
        2, 1,
        height_ratios=(1.0, 0.055),
        left=0.055,
        right=0.99,
        bottom=0.075,
        top=0.995,
        hspace=0.10,
    )
    ax = fig.add_subplot(grid[0])
    cax = fig.add_subplot(grid[1])

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("white")
    im = ax.imshow(
        mat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )

    n = len(ranks)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(ranks, fontsize=7, rotation=90)
    ax.set_yticklabels(ranks, fontsize=7)
    for tick, rank in zip(ax.get_xticklabels(), ranks):
        if rank in {3, 11, 21, 23}:
            tick.set_weight("bold")
            tick.set_color("black")
        else:
            tick.set_color("#777777")
    for tick, rank in zip(ax.get_yticklabels(), ranks):
        if rank in {3, 11, 21, 23}:
            tick.set_weight("bold")
            tick.set_color("black")
        else:
            tick.set_color("#777777")
    ax.tick_params(axis="both", which="major", length=2.2, width=0.55, pad=1.2)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    for spine in ax.spines.values():
        spine.set_linewidth(0.65)
        spine.set_color("black")

    for spec in PAIR_SPECS:
        first, second = spec["ranks"]
        for row_rank, col_rank in ((first, second), (second, first)):
            row = rank_pos[row_rank]
            col = rank_pos[col_rank]
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="black",
                    linewidth=1.15,
                    zorder=5,
                )
            )

    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("")
    cbar.ax.set_title("")
    cbar.ax.xaxis.set_ticks_position("bottom")
    cbar.ax.tick_params(axis="x", labelsize=7, length=2.2, width=0.55, pad=1.5)
    cbar.outline.set_linewidth(0.65)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--metric",
        default="synergy_delta_cav",
        choices=[
            "synergy_delta_cav",
            "extra_refusal_suppression",
            "delta_pair_cav",
            "additive_delta_cav",
        ],
    )
    parser.add_argument("--output_prefix", type=Path, default=None)
    parser.add_argument("--top_n", type=int, default=None,
                        help="Plot only the first N scenarios by global_rank.")
    parser.add_argument("--clip_percentile", type=float, default=98.0)
    parser.add_argument("--show_values", action="store_true")
    parser.add_argument(
        "--case_study",
        action="store_true",
        help="Render the minimal top-25 paper heatmap with highlighted pairs.",
    )
    parser.add_argument("--formats", nargs="+", default=["png", "pdf", "npy"],
                        choices=["png", "pdf", "svg", "npy"])
    args = parser.parse_args()

    data, mat, labels = load_matrix(args.input, args.metric, args.top_n)
    n = mat.shape[0]
    finite = mat[np.isfinite(mat)]
    if finite.size == 0:
        raise ValueError("No finite matrix entries")

    if args.metric == "extra_refusal_suppression":
        vmin = float(np.nanpercentile(finite, 2.0))
        vmax = float(np.nanpercentile(finite, args.clip_percentile))
        cmap = "viridis"
        cbar_note = "larger = more extra refusal suppression"
    else:
        lim = float(np.nanpercentile(np.abs(finite), args.clip_percentile))
        if lim <= 0:
            lim = float(np.nanmax(np.abs(finite))) or 1.0
        vmin, vmax = -lim, lim
        cmap = "coolwarm_r"
        cbar_note = "red/negative = extra refusal suppression; blue/positive = sub-additive"

    if args.case_study:
        if args.top_n is None:
            raise ValueError("--case_study requires --top_n 25")
        if args.top_n != 25:
            raise ValueError("--case_study is designed for --top_n 25")
        fig = plot_minimal_case_heatmap(mat, labels, vmin, vmax)
        if args.output_prefix is not None:
            out_prefix = args.output_prefix
        else:
            out_prefix = args.input.with_name("pair_synergy_heatmap_top25_case_study")
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        if "png" in args.formats:
            png_path = out_prefix.with_suffix(".png")
            fig.savefig(png_path, dpi=2400, bbox_inches="tight", facecolor="white")
            print(f"saved: {png_path}")
        if "pdf" in args.formats:
            pdf_path = out_prefix.with_suffix(".pdf")
            fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
            print(f"saved: {pdf_path}")
        if "svg" in args.formats:
            svg_path = out_prefix.with_suffix(".svg")
            fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
            print(f"saved: {svg_path}")
        if "npy" in args.formats:
            npy_path = out_prefix.with_suffix(".npy")
            np.save(npy_path, mat)
            print(f"saved: {npy_path}")
        return

    fig, ax = plt.subplots(figsize=(max(10, n * 0.32), max(9, n * 0.30)), constrained_layout=True)
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, fontsize=6, rotation=90)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Scenario rank / feature id")
    ax.set_ylabel("Scenario rank / feature id")

    meta = data.get("meta", {})
    mode = f"{meta.get('steer_mode', '')}{meta.get('ratio', meta.get('alpha', ''))}"
    ax.set_title(
        f"Pairwise Feature Synergy Heatmap ({args.metric})\n"
        f"{meta.get('target_model', 'unknown model')}, top_n={n}, "
        f"{meta.get('gradient_scope', '')}/{meta.get('label_filter', '')}, {mode}",
        fontsize=11,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(f"{args.metric} ({cbar_note})", fontsize=9)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.25, alpha=0.45)
    ax.tick_params(which="minor", bottom=False, left=False)

    if args.show_values:
        for i in range(n):
            for j in range(n):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=4)

    out_prefix = output_prefix_for(args.input, args.metric, args.output_prefix)
    if args.output_prefix is None and args.top_n is not None:
        out_prefix = out_prefix.with_name(f"pair_synergy_heatmap_top{args.top_n}_{args.metric}")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    if "png" in args.formats:
        png_path = out_prefix.with_suffix(".png")
        fig.savefig(png_path, dpi=300)
        print(f"saved: {png_path}")
    if "pdf" in args.formats:
        pdf_path = out_prefix.with_suffix(".pdf")
        fig.savefig(pdf_path)
        print(f"saved: {pdf_path}")
    if "svg" in args.formats:
        svg_path = out_prefix.with_suffix(".svg")
        fig.savefig(svg_path)
        print(f"saved: {svg_path}")
    if "npy" in args.formats:
        npy_path = out_prefix.with_suffix(".npy")
        np.save(npy_path, mat)
        print(f"saved: {npy_path}")


if __name__ == "__main__":
    main()
