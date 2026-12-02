"""Create separate latency and token comparison plots from benchmark runs.csv files.

    uv run python llm-api-benchmark/plot_comparison.py result1 label1 result2 label2
    uv run python llm-api-benchmark/plot_comparison.py result1 label1 --metric ask_s
    uv run python llm-api-benchmark/plot_comparison.py run1 "Modell A" run2 "Modell B" run3 "Modell C"

Provide run IDs with their labels as pairs. Only complete successful runs are used.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

from benchmark_usage import TOKEN_FIELDS

RESULTS = Path(__file__).resolve().parent / "results"
METRICS = {
    "api_s": "API-Zeit pro Benchmark-Durchlauf",
    "total_s": "Gesamtzeit pro Benchmark-Durchlauf (ohne Retrieval)",
    "ask_s": "Ask-Zeit",
    "verify_s": "Verify-Zeit",
}


def run_id(value):
    if value in (".", "..") or "/" in value or "\\" in value or not value:
        raise argparse.ArgumentTypeError("Bitte nur den Run-Ordnernamen angeben.")
    return value


def load_values(identifier, metric):
    tokens = metric in TOKEN_FIELDS
    path = RESULTS / identifier / "runs.csv"
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not {"status", metric}.issubset(reader.fieldnames or []):
            if tokens and "status" in (reader.fieldnames or []):
                print(f"{identifier}: keine Spalte {metric} (älterer Benchmark).",
                      file=sys.stderr)
                return []
            raise ValueError(f"{path}: Spalten status und {metric} erforderlich.")
        values, excluded = [], 0
        for row in reader:
            if row["status"] != "ok":
                excluded += 1
                continue
            if tokens and row[metric] in (None, ""):
                excluded += 1
                continue
            try:
                value = float(row[metric])
            except (ValueError, TypeError):
                raise ValueError(f"{path}: ungültiger Wert für {metric}.") from None
            if not math.isfinite(value) or value < 0 or (tokens and not value.is_integer()):
                raise ValueError(f"{path}: ungültiger Wert für {metric}: {value}.")
            values.append(value)
    if excluded:
        print(f"{identifier}: {excluded} Durchläufe für {metric} ausgeschlossen "
              "(fehlgeschlagen, unvollständig oder fehlende Nutzungsdaten).", file=sys.stderr)
    if not values:
        if tokens:
            return []
        raise ValueError(f"{identifier}: keine erfolgreichen Durchläufe vorhanden.")
    if len(values) < 2:
        print(f"{identifier}: nur ein Messwert, keine aussagekräftige Verteilung.",
              file=sys.stderr)
    return values


def draw_boxes(ax, datasets, labels, title, unit):
    """Draw boxplots for one or more datasets with their labels."""
    tick_labels = [f"{label}\n(n={len(data)})" for label, data in zip(labels, datasets)]
    boxes = ax.boxplot(
        datasets, tick_labels=tick_labels,
        patch_artist=True, showmeans=False, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    colors = ["#71b7e6", "#f2b36d", "#90c695", "#e59ba8", "#d4a5d4", "#f4ca64"]
    for box, color in zip(boxes["boxes"], colors * (len(datasets) // len(colors) + 1)):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Provide run IDs with labels as pairs: result1 label1 result2 label2 ...")
    parser.add_argument("pairs", nargs="+", metavar="RUN_ID LABEL",
                        help="run ID and label pairs (at least one pair)")
    parser.add_argument("--metric", choices=METRICS, default="api_s",
                        help="Messgröße (Standard: %(default)s)")
    parser.add_argument("--output", type=Path, help="Ausgabedatei, z. B. vergleich.png")
    parser.add_argument("--token-output", type=Path,
                        help="separate Ausgabedatei für die Tokenanzahl")
    parser.add_argument("--show", action="store_true", help="Diagramm auch anzeigen")
    args = parser.parse_args()
    
    if len(args.pairs) % 2 != 0:
        parser.error("Bitte Run-IDs und Labels paarweise angeben: result1 label1 result2 label2")
    
    runs = []
    labels = []
    for i in range(0, len(args.pairs), 2):
        run_identifier = args.pairs[i]
        label = args.pairs[i + 1]
        try:
            run_id(run_identifier)
        except argparse.ArgumentTypeError as e:
            parser.error(f"Ungültige Run-ID '{run_identifier}': {e}")
        runs.append(run_identifier)
        labels.append(label)
    
    if len(set(runs)) != len(runs):
        parser.error("Bitte unterschiedliche Run-IDs angeben.")
    
    try:
        datasets = [load_values(run, args.metric) for run in runs]
        token_datasets = {metric: [load_values(run, metric) for run in runs]
                         for metric in TOKEN_FIELDS}
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Determine figure width based on number of datasets
    width = max(8, min(16, 4 + len(datasets) * 2))
    fig, ax = plt.subplots(figsize=(width, 5))
    draw_boxes(ax, datasets, labels, METRICS[args.metric], "Zeit (Sekunden)")
    fig.text(0.5, 0.025, "Linie: Median",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    
    run_ids_part = "_".join(runs) if len(runs) <= 3 else f"{runs[0]}_and_{len(runs) - 1}_more"
    output = args.output or RESULTS / f"comparison_{run_ids_part}_{args.metric}.png"
    figures = [(fig, output)]
    
    if any(all(data for data in metric_data) for metric_data in token_datasets.values()):
        token_fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        titles = ("Eingabetokens", "Ausgabetokens", "Gesamttokens")
        for ax, metric, title in zip(axes, TOKEN_FIELDS, titles):
            metric_data = token_datasets[metric]
            if all(data for data in metric_data):
                draw_boxes(ax, metric_data, labels, title, "Tokenanzahl")
            else:
                ax.set_title(title)
                ax.text(0.5, 0.5, "Keine vergleichbaren Nutzungsdaten",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
        token_fig.suptitle("Tokenanzahl pro Benchmark-Durchlauf")
        token_fig.text(0.5, 0.025, "Linie: Median · API-Nutzungsdaten, keine Schätzung",
                       ha="center", fontsize=9)
        token_fig.tight_layout(rect=(0, 0.06, 1, 0.94))
        token_output = args.token_output or (
            output.with_name(f"{output.stem}_tokens{output.suffix}") if args.output else
            RESULTS / f"comparison_{run_ids_part}_tokens.png")
        if token_output.resolve() == output.resolve():
            parser.error("Zeit- und Tokengrafik benötigen unterschiedliche Ausgabedateien.")
        figures.append((token_fig, token_output))
    else:
        print("Keine vergleichbaren Tokenangaben: nur Zeitgrafik erstellt. "
              "Benchmarks für Tokenmessungen erneut ausführen.", file=sys.stderr)
    try:
        for figure, path in figures:
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, dpi=180)
            print(f"Diagramm gespeichert: {path}")
    except (OSError, ValueError) as error:
        parser.error(f"Diagramm konnte nicht gespeichert werden: {error}")
    if args.show:
        plt.show()
    for figure, _ in figures:
        plt.close(figure)


if __name__ == "__main__":
    main()
