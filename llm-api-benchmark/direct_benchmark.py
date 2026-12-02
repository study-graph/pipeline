"""Ask 'Why is the sky blue?' five times using the current LLM_* configuration.

    uv run python llm-api-benchmark/direct_benchmark.py

No pipeline, retrieval, claim extraction or verification. Run once per .env
configuration; compare the resulting folder names with plot_comparison.py.
"""
import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import llm
from benchmark_usage import TOKEN_FIELDS, token_counts, token_summary

QUESTION = "Why is the sky blue?"


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("muss mindestens 1 sein")
    return value


def summary(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean_s": statistics.mean(values),
            "median_s": statistics.median(values),
            "stdev_s": statistics.stdev(values) if len(values) > 1 else None,
            "min_s": min(values), "max_s": max(values), "values_s": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--timeout", type=positive_int, default=120,
                        help="Timeout pro API-Aufruf in Sekunden")
    parser.add_argument("--output", type=Path, help="neuer Ergebnisordner")
    args = parser.parse_args()
    settings = llm.resolve("answer")
    # Reuse one client; SDK imports and client construction are outside the timer.
    chat = llm._chat(settings, temperature=None, as_json=False, timeout=args.timeout)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "llm-api-benchmark" / "results" / f"direct_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Modell: {settings[0]} / {settings[1]}\nFrage: {QUESTION}", flush=True)

    rows, answers = [], []
    for number in range(1, args.runs + 1):
        print(f"Aufruf {number}/{args.runs} ...", flush=True)
        row = {"endpoint": settings[1], "run": number, "status": "ok",
               "ask_s": None, "total_s": None, "answer_chars": 0,
               "error_type": "", "api_calls": 1, "api_s": None}
        row.update(dict.fromkeys(TOKEN_FIELDS))
        text = ""
        start = perf_counter()
        try:
            try:
                # Only the fixed question, with no system prompt or conversation history.
                response = chat.invoke([("human", QUESTION)])
            finally:
                row["api_s"] = perf_counter() - start
            row.update(token_counts(response))
            text = response.text.strip()
            if not text:
                raise llm.LLMError("Response contains no text")
            row["answer_chars"] = len(text)
        except Exception as error:
            # Avoid saving provider error messages that might expose credentials.
            row.update(status="failed", error_type=type(error).__name__)
        finally:
            row["total_s"] = perf_counter() - start
            row["ask_s"] = row["total_s"]
        rows.append(row)
        answers.append({"run": number, "answer": text})
        with (output / "runs.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        (output / "answers.json").write_text(
            json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  {row['status']}: {row['api_s']:.3f} s, "
               f"{row['answer_chars']} Zeichen, "
               f"{row['total_tokens'] if row['total_tokens'] is not None else 'n/a'} Tokens"
              + (f" ({row['error_type']})" if row["error_type"] else ""), flush=True)

    stats = summary([row["api_s"] for row in rows if row["status"] == "ok"])
    report = {
        "benchmark": "direct", "created_at": stamp, "question": QUESTION,
        "requested_runs": args.runs, "timeout_s": args.timeout,
        "endpoint": {"provider": settings[0], "model": settings[1],
                     "url": settings[2], "reasoning": settings[4]},
        "summary": {"api_s": stats, **token_summary([
            row for row in rows if row["status"] == "ok"])}, "runs": rows,
        "notes": [
            "One independent request per run; no retrieval, claims or verification.",
            "Latency is measured until the full response, not the first token.",
            "API latency includes network/SDK overhead, excludes client construction.",
            "No warm-up; first request may include connection setup and model loading.",
            "Statistics exclude failed requests.",
            "Same question does not guarantee equal output length or reasoning effort.",
            "Tokens are provider-reported; missing usage is null, not zero.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nErfolgreich: {stats['n']}/{args.runs}")
    if stats["n"]:
        spread = f"{stats['stdev_s']:.3f} s" if stats["stdev_s"] is not None else "n/a"
        print(f"Ø {stats['mean_s']:.3f} s · Median {stats['median_s']:.3f} s · "
              f"SD {spread} · Min–Max {stats['min_s']:.3f}–{stats['max_s']:.3f} s")
    print(f"Ergebnisse: {output}")
    return 0 if stats["n"] == args.runs else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"Benchmark konnte nicht abgeschlossen werden ({type(error).__name__}).",
              file=sys.stderr)
        sys.exit(1)
