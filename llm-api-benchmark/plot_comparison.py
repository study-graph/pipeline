"""Create two boxplots from llm-api-benchmark/results/<run-id>/runs.csv.

    uv run python llm-api-benchmark/plot_comparison.py LOCAL_RUN_ID DHBW_RUN_ID
    uv run python llm-api-benchmark/plot_comparison.py LOCAL_RUN_ID DHBW_RUN_ID --metric ask_s

The first run is local, the second DHBW. Only complete successful runs are used.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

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


def load_times(identifier, metric):
    path = RESULTS / identifier / "runs.csv"
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not {"status", metric}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: Spalten status und {metric} erforderlich.")
        values, excluded = [], 0
        for row in reader:
            if row["status"] != "ok":
                excluded += 1
                continue
            try:
                seconds = float(row[metric])
            except (ValueError, TypeError):
                raise ValueError(f"{path}: ungültige Zeit für {metric}.") from None
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"{path}: Zeit muss endlich und nicht negativ sein.")
            values.append(seconds)
    if excluded:
        print(f"{identifier}: {excluded} fehlgeschlagene/unvollständige Durchläufe "
              "ausgeschlossen.", file=sys.stderr)
    if not values:
        raise ValueError(f"{identifier}: keine erfolgreichen Durchläufe vorhanden.")
    if len(values) < 2:
        print(f"{identifier}: nur ein Messwert, keine aussagekräftige Verteilung.",
              file=sys.stderr)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("local_run", type=run_id, help="Ordnername des lokalen Runs")
    parser.add_argument("dhbw_run", type=run_id, help="Ordnername des DHBW-Runs")
    parser.add_argument("--metric", choices=METRICS, default="api_s",
                        help="Messgröße (Standard: %(default)s)")
    parser.add_argument("--output", type=Path, help="Ausgabedatei, z. B. vergleich.png")
    parser.add_argument("--show", action="store_true", help="Diagramm auch anzeigen")
    args = parser.parse_args()
    if args.local_run == args.dhbw_run:
        parser.error("Bitte zwei unterschiedliche Run-IDs angeben.")
    try:
        local = load_times(args.local_run, args.metric)
        dhbw = load_times(args.dhbw_run, args.metric)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    boxes = ax.boxplot(
        [local, dhbw], tick_labels=[f"Lokales LLM\n(n={len(local)})",
                                    f"DHBW-Endpunkt\n(n={len(dhbw)})"],
        patch_artist=True, showmeans=False, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for box, color in zip(boxes["boxes"], ["#71b7e6", "#f2b36d"]):
        box.set_facecolor(color)
        box.set_alpha(0.75)
    ax.set_title(METRICS[args.metric])
    ax.set_ylabel("Zeit (Sekunden)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.025, "Linie: Median",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    output = args.output or RESULTS / (
        f"comparison_{args.local_run}_{args.dhbw_run}_{args.metric}.png")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
    except (OSError, ValueError) as error:
        parser.error(f"Diagramm konnte nicht gespeichert werden: {error}")
    print(f"Diagramm gespeichert: {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
