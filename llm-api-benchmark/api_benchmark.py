"""Benchmark the pipeline's current .env configuration with five ask/verify runs.

From the project root:
    uv run python llm-api-benchmark/api_benchmark.py
    uv run python llm-api-benchmark/api_benchmark.py --question "Was ist TCP?" --runs 5

Uses LLM_* and VERIFY_* exactly as the pipeline does. To compare DHBW and a local
model, run once with each .env configuration. Each start saves separate results.
"""
import argparse
import csv
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

# Load the project's .env even when started from another working directory.
# As in config.py, existing shell variables take priority.
load_dotenv(ROOT / ".env")

import llm
from benchmark_usage import TOKEN_FIELDS, sum_tokens, token_counts, token_summary
from answering import answer
from claimcal import check
from config import INDEX_DIR


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("muss mindestens 1 sein")
    return value


def summary(values):
    """Distribution in seconds; standard deviation is the sample deviation."""
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean_s": statistics.mean(values),
            "median_s": statistics.median(values),
            "stdev_s": statistics.stdev(values) if len(values) > 1 else None,
            "min_s": min(values), "max_s": max(values), "values_s": values}


def run_once(endpoint, number, question, chunks, calls):
    """Keep the pipeline intact, but time each blocking chat.invoke separately."""
    row = {"endpoint": endpoint["name"], "run": number, "status": "ok",
           "ask_s": None, "verify_s": None, "total_s": None,
           "claims": 0, "answer_chars": 0, "error_type": ""}
    phase = "ask"
    original_chat = llm._chat
    own_calls = []

    class TimedChat:
        def __init__(self, chat):
            self.chat = chat

        def invoke(self, messages):
            call = {"endpoint": endpoint["name"], "run": number,
                    "phase": phase, "call": len(own_calls) + 1, "status": "ok"}
            call.update(dict.fromkeys(TOKEN_FIELDS))
            start = perf_counter()
            try:
                response = self.chat.invoke(messages)
            except Exception as error:
                call.update(status="failed", error_type=type(error).__name__)
                raise
            finally:
                call["seconds"] = perf_counter() - start
                own_calls.append(call)
            call.update(token_counts(response))
            return response

    def timed_chat(settings, temperature, as_json, timeout):
        # Client construction/imports are not part of the API response measurement.
        return TimedChat(original_chat(settings, temperature, as_json, timeout))

    # Keep the configured answer/verify roles intact; only instrument API timing.
    start = perf_counter()
    try:
        with patch.object(llm, "_chat", side_effect=timed_chat), \
                patch.object(answer, "retrieve", return_value=chunks):
            phase_start = perf_counter()
            try:
                result = answer.answer(question)
            finally:
                row["ask_s"] = perf_counter() - phase_start
            row["answer_chars"] = len(result["answer"])
            phase = "verify"
            phase_start = perf_counter()
            try:
                checked = check.check(result["answer"], chunks, question)
            finally:
                row["verify_s"] = perf_counter() - phase_start
            row["claims"] = len(checked["claims"])
            # Do not count skipped/failed verification as a fast successful run.
            if (result["invalid"] or not any(c["evidence"] for c in checked["claims"])
                    or any(c.get("failed") for c in checked["claims"])):
                row["status"] = "incomplete"
    except (llm.LLMError, ValueError, OSError) as error:
        # Error messages may contain credentials; store only the exception type.
        row.update(status="failed", error_type=type(error).__name__)
    finally:
        row["total_s"] = perf_counter() - start
        row["api_calls"] = len(own_calls)
        row["api_s"] = sum(c["seconds"] for c in own_calls)
        row.update(sum_tokens(own_calls))
        calls.extend(own_calls)
    return row


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--question", default="Wie funktioniert der 3-way Handshake?")
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--index", default=INDEX_DIR)
    parser.add_argument("--output", type=Path, help="neuer Ergebnisordner")
    args = parser.parse_args()

    # Stable project-relative paths, also when invoked from another directory.
    index = Path(args.index)
    if not index.is_absolute():
        index = ROOT / index
    os.chdir(ROOT)
    settings = llm.resolve("answer")
    endpoint = {"name": settings[1], "settings": settings,
                "verify_settings": llm.resolve("verify")}
    endpoints = [endpoint]
    print(f"Ask: {settings[0]} / {settings[1]}")
    print(f"Verify: {endpoint['verify_settings'][0]} / {endpoint['verify_settings'][1]}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "llm-api-benchmark" / "results" / stamp
    # Refuse to overwrite earlier benchmark results.
    output.mkdir(parents=True, exist_ok=False)
    print("Lade Quellen einmalig (Retrieval ist nicht Teil der Messung) ...", flush=True)
    chunks = answer.retrieve(args.question, str(index))
    if not chunks:
        raise ValueError("Keine Quellen gefunden; zuerst Dokumente ingestieren.")

    rows, calls = [], []
    for number in range(1, args.runs + 1):
        print(f"{endpoint['name']} {number}/{args.runs}: Ask + Verify ...", flush=True)
        row = run_once(endpoint, number, args.question, chunks, calls)
        rows.append(row)
        write_csv(output / "runs.csv", rows)
        write_csv(output / "api_calls.csv", calls)
        print(f"  {row['status']}: gesamt {row['total_s']:.3f} s, "
               f"API {row['api_s']:.3f} s ({row['api_calls']} Aufrufe), "
               f"{row['total_tokens'] if row['total_tokens'] is not None else 'n/a'} Tokens",
               flush=True)

    distributions = {}
    for endpoint in endpoints:
        name = endpoint["name"]
        successful = [r for r in rows if r["endpoint"] == name and r["status"] == "ok"]
        distributions[name] = {
            metric: summary([r[metric] for r in successful])
            for metric in ("ask_s", "verify_s", "total_s", "api_s")
        }
        distributions[name].update(token_summary(successful))
        for phase in ("ask", "verify"):
            distributions[name][f"{phase}_api_call_s"] = summary([
                c["seconds"] for c in calls
                if c["endpoint"] == name and c["phase"] == phase and c["status"] == "ok"
            ])
        print(f"\n{name}: {len(successful)}/{args.runs} vollständige Durchläufe")
        for metric in ("ask_s", "verify_s", "total_s"):
            stats = distributions[name][metric]
            if stats["n"]:
                spread = f"{stats['stdev_s']:.3f}" if stats["stdev_s"] is not None else "n/a"
                print(f"  {metric}: Ø {stats['mean_s']:.3f} s, "
                      f"Median {stats['median_s']:.3f} s, SD {spread} s, "
                      f"Min–Max {stats['min_s']:.3f}–{stats['max_s']:.3f} s")

    report = {
        "created_at": stamp, "question": args.question, "index": str(index),
        "source_ids": [c["id"] for c in chunks], "runs_per_endpoint": args.runs,
        "endpoints": [{"name": e["name"], "provider": e["settings"][0],
                       "model": e["settings"][1], "url": e["settings"][2],
                       "reasoning": e["settings"][4],
                       "verify": {"provider": e["verify_settings"][0],
                                  "model": e["verify_settings"][1],
                                  "url": e["verify_settings"][2],
                                  "reasoning": e["verify_settings"][4]}}
                      for e in endpoints],
        "notes": [
            "API latency: blocking invoke until full response, not time to first token.",
            "API latency includes network/SDK overhead, excludes client construction.",
            "Ask/verify/total include local processing, but exclude retrieval.",
            "No warm-up: first run may include model loading (cold start).",
            "Verify includes claim decomposition, three probes and format recovery calls.",
            "Run statistics exclude failed/incomplete runs; call statistics include all successful calls.",
            "Answers/claims may differ between models, so verify workload can differ.",
            "Answer and verify use the current LLM_* and VERIFY_* configuration unchanged.",
            "Tokens sum all API calls per run, including verification and format recovery.",
            "Missing token usage in any call makes that run's count null, not a partial sum.",
        ],
        "summary": distributions, "runs": rows, "api_calls": calls,
    }
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nErgebnisse: {output}")
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (llm.LLMError, ValueError, OSError) as error:
        print(f"Benchmark konnte nicht abgeschlossen werden ({type(error).__name__}).",
              file=sys.stderr)
        sys.exit(1)
