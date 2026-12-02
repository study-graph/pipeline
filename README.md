# RAG pipeline for lecture material

This repository turns lecture material (slide decks, scripts, papers) into a searchable
index and answers questions from it with cited sources.

The pipeline runs locally. The embedding model runs on the CPU, the index is a directory
of files, and the language model that writes the answers is configurable, including a
local one.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- For `ask`: access to a language model, either a local server such as Ollama or an API key

## Setup

```sh
uv sync
```

Optionally, copy `.env.example` to `.env` and customize settings for your environment:

```sh
cp .env.example .env
# edit .env with your values
```

The first `ingest` downloads the embedding model `intfloat/multilingual-e5-small`
(about 470 MB) from Hugging Face. Afterwards the pipeline works offline; setting
`HF_HUB_OFFLINE=1` skips the update check and silences the related warning.

## Usage

### Add documents to the index

```sh
uv run python pipeline.py ingest data/slides.pdf script.md
uv run python pipeline.py ingest data/corpus/               # every supported file below corpus/
uv run python pipeline.py ingest data/slides.pdf --save-steps debug/
```

Supported inputs are PDF and plain text or markdown. The type is detected from the file
content, not from the extension. nly chunks with new content are embedded again.
A file whose content has not changed since its last
ingest is skipped; of a changed file, o
| Option | Effect |
| --- | --- |
| `--index DIR` | Index directory, default `index/` |
| `--force` | Process unchanged files as well |
| `--save-steps DIR` | Also write the parsed and the cleaned text there, for inspection |

### Search without a language model

```sh
uv run python -m retrieval.embedder "Wie funktioniert der 3-way Handshake?"
```

Prints the five most similar chunks with document, page range, heading path and
similarity score. Use this to judge retrieval on its own.

### Ask a question

```sh
uv run python pipeline.py ask "Wie funktioniert der 3-way Handshake?"
uv run python pipeline.py ask "..." --prompt-only      # print the prompt, call no model
```

The answer is printed while the model writes it (streaming with all providers).
The retrieved chunks are numbered `[1]`, `[2]`, ... in the prompt and the model is told
to cite these numbers. After generation, every cited number is checked against the
sources that were given. The output lists the cited sources with document, page and
chunk id.

| Exit code | Meaning |
| --- | --- |
| 0 | Answer produced; a warning is printed if it cites no source |
| 1 | Index empty, model unreachable, or configuration incomplete |
| 2 | The answer cites a source number that was not given |

This check establishes that a cited source exists, not that it supports the statement.
`--verify` checks the latter:

```sh
uv run python pipeline.py ask "..." --verify                   # claims, verdicts, confidence
uv run python pipeline.py ask "..." --verify --save data/runs/run.json   # also store the run
```

It warns below `--threshold` (default 0.7) and exits with 3 if the check itself fails.
Without `calibration.json` the confidence is uncalibrated and not a probability. With a
local reasoning model set `VERIFY_REASONING=none`; otherwise the check can time out.

## Configuration

Settings are read from a `.env` file in the project root, with fallback to built-in
defaults. See `.env.example` for all available options.

### Environment variables

Values can be set via environment variables (highest priority), `.env` file, or defaults.
Environment variables override `.env` values:

```sh
# via .env
LLM_MODEL=gemma4:31b
LLM_URL=http://localhost:11434/v1/chat/completions

# or via shell (overrides .env)
export LLM_MODEL=llama3.2:3b
uv run python pipeline.py ask "question"
```

### Language models

The provider is set via the `LLM_PROVIDER`, `LLM_MODEL`, `LLM_URL` and `LLM_API_KEY`
variables. Calls use `langchain-openai`, `langchain-google-genai` and
`langchain-anthropic`; install the
dependencies with `uv sync`. To use `gemini`, set provider, model, API key and
`LLM_URL=https://generativelanguage.googleapis.com`; for Ollama (default), only
`LLM_MODEL` usually needs to change. Gemini now uses the GenerateContent API. Legacy
URLs ending in `/v1beta/interactions` are converted to the API base URL. All
providers support streaming through LangChain.

| Variable | Meaning | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini`, `openai` or `anthropic` | `openai` |
| `LLM_MODEL` | Model name | `qwen3.6:35b-a3b-q4_K_M` |
| `LLM_URL` | Endpoint | `http://localhost:11434/v1/chat/completions` |
| `LLM_API_KEY` | API key | Required for `gemini` and `anthropic`, optional for `openai` |

Claim decomposition and verification use their own role with settings
`VERIFY_PROVIDER`, `VERIFY_MODEL`, `VERIFY_URL` and `VERIFY_API_KEY`. A setting that is not
set falls back to the `LLM_` setting of the same name; model, endpoint and key fall back
only while both roles use the same provider. Verification can thus run on another model
than answer generation without code changes.

`LLM_REASONING` and `VERIFY_REASONING` set how much a reasoning model thinks before it
answers (`reasoning_effort` for `openai` and `anthropic`, `thinking_level` for `gemini`). Unset leaves the
provider default. With a local reasoning model, thinking takes most of the response time:
for qwen3.6:35b-a3b on Ollama, `none` reduced the answer from 71 s to 13 s.

`openai` stands for any endpoint that speaks the OpenAI chat completions format. This
includes local servers. `LLM_URL` accepts either the full chat-completions endpoint
or its API base URL (for example, `http://localhost:11434/v1`).

### Example: local model with Ollama

Run `ollama serve` in another terminal, then set in `.env`:

```dotenv
LLM_PROVIDER=openai
LLM_URL=http://localhost:11434/v1/chat/completions
LLM_MODEL=gemma4:31b
```

Or set them directly in the shell:

```sh
export LLM_PROVIDER=openai
export LLM_URL=http://localhost:11434/v1/chat/completions
export LLM_MODEL=gemma4:31b
uv run python pipeline.py ask "question"
```

### Example: Claude with Anthropic

Set all four values in `.env` to replace the local Ollama configuration:

```dotenv
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-5
LLM_URL=https://api.anthropic.com
LLM_API_KEY=your-anthropic-api-key
```

`LLM_URL` also accepts the full endpoint `https://api.anthropic.com/v1/messages`.
Leave `LLM_REASONING` unset unless the chosen model supports adaptive thinking and
effort (`low`, `medium`, `high`, `xhigh`, `max`). `none` explicitly disables thinking
on models that allow it. Anthropic always uses the provider's default temperature;
temperature overrides are omitted because newer models reject the parameter.
Responses have an output limit of 8192 tokens. JSON verification uses the existing
JSON instruction and parser, not OpenAI JSON mode.

To use Claude only for verification, set `VERIFY_PROVIDER=anthropic`,
`VERIFY_MODEL=claude-sonnet-4-5` and `VERIFY_API_KEY=your-anthropic-api-key` instead.
Its endpoint defaults to `https://api.anthropic.com` when `VERIFY_URL` is unset
and answer generation uses another provider.

## LLM API benchmark

The scripts in `llm-api-benchmark/` compare response times of the DHBW endpoint and a
local model. Each start benchmarks **one current configuration**, with five sequential
runs by default. Run once per endpoint, then compare the two result folders.

Install dependencies with `uv sync` and run the commands below from the repository root.
Both benchmarks load the root `.env`; existing shell variables take priority. They do
not modify the configuration.

### Direct API benchmark (recommended for latency comparisons)

```sh
uv run python llm-api-benchmark/direct_benchmark.py
```

Sends **"Why is the sky blue?"** five times as independent requests, without a system
prompt, conversation history, retrieval, claim extraction or verification. It uses the
current `LLM_PROVIDER`, `LLM_MODEL`, `LLM_URL`, `LLM_API_KEY` and `LLM_REASONING` settings;
`VERIFY_*` settings are not used. No document index is required.

For a local OpenAI-compatible server, for example:

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=qwen3.6:35b-mlx
LLM_URL=http://localhost:11434/v1
LLM_API_KEY=
```

Use a model name actually available on your running local server. Remove the remote
API key when switching to an unauthenticated local server. Set `LLM_REASONING` only if
the model supports it; otherwise leave it unset.

After the local run, change `.env` to your DHBW model, endpoint and credentials, then
run the same command again. Record the folder name printed by each start.

Optional settings:

```sh
uv run python llm-api-benchmark/direct_benchmark.py --runs 20 --timeout 300
```

`--timeout` is the per-request timeout in seconds (default: 120). `--output DIR` selects
a new result directory; an existing directory is refused to prevent overwriting runs.

### Pipeline benchmark: Ask + Verify

```sh
uv run python llm-api-benchmark/api_benchmark.py
uv run python llm-api-benchmark/api_benchmark.py --question "Was ist TCP?" --runs 5
```

Requires an ingested index. The default question is "Wie funktioniert der 3-way
Handshake?". Retrieval runs once before measurement, and all repetitions reuse the
same retrieved sources. Each repetition generates an answer, extracts its claims and
verifies them using the existing pipeline. `LLM_*` and `VERIFY_*` settings are preserved,
including their normal fallbacks. For an endpoint comparison, make sure verification
does not still point to a different endpoint through explicit `VERIFY_*` values.

Additional options are `--index DIR` and `--output DIR`. Unlike the direct benchmark,
the number and size of verification calls can vary with the generated claims and any
format-recovery calls. Pipeline runs therefore measure the workflow, not a fixed API
workload. Do not mix direct and pipeline runs in a latency comparison.

### Results and CSV fields

Each start creates a separate directory under `llm-api-benchmark/results/`:

- Pipeline: `<UTC timestamp>/` with `runs.csv`, `api_calls.csv` and `summary.json`.
- Direct: `direct_<UTC timestamp>/` with `runs.csv`, `answers.json` and `summary.json`.

Generated results and diagrams are ignored by Git. `summary.json` records the model
configuration (without API keys), measurements and statistics. The direct benchmark
also saves the generated answers for inspection.

| Field in `runs.csv` | Meaning |
| --- | --- |
| `endpoint` | Configured answer model name, not the endpoint URL |
| `run` | Repetition number within this start |
| `status` | `ok`, `failed`, or `incomplete` (pipeline only) |
| `ask_s` | Ask phase including local processing; direct: same as `total_s` |
| `verify_s` | Claim extraction and verification including local processing; pipeline only |
| `total_s` | Whole measured repetition, excluding retrieval and result-file writes |
| `api_s` | Sum of API-call durations; direct: the single request duration |
| `api_calls` | Number of API calls, including failed calls and recovery calls |
| `input_tokens` | Provider-reported input tokens; pipeline: sum across all API calls |
| `output_tokens` | Provider-reported output tokens; pipeline: sum across all API calls |
| `total_tokens` | Total input and output tokens per run |
| `claims` | Number of extracted claims after completed verification; pipeline only |
| `answer_chars` | Length of the generated answer in characters |
| `error_type` | Exception class on failure; full error messages are not saved |

All durations are in **seconds**. API timing measures the blocking call until the
**complete response**, not the first token. It includes network and SDK overhead but
excludes client construction. Phase/total timings also include local processing;
the pipeline benchmark includes client construction in these timings, while the
direct benchmark constructs and reuses its client before measurement.

Token counts come from the response's API usage metadata, not from character counts
or a local tokenizer. Unknown counts are empty in CSV and `null` in JSON. Pipeline
counts include Ask, claim extraction, verification and format-recovery calls; a count
is only summed if every call reported it. `api_calls.csv` also records tokens per call.
`summary.json` includes token distributions for successful runs with known counts.
Cache and reasoning tokens follow the provider's accounting and are not added again;
token counts are not necessarily the same as billable tokens or visible answer length.

`failed` means a request or processing step raised an error. `incomplete` means the
pipeline returned, but citations were invalid, no claims had usable evidence, or some
verification verdicts were missing. In particular, zero extracted claims skips the
verification probes: two calls can mean only Ask and claim extraction. A `claims` value
of zero on a failed run does not prove that the answer contained no claims.

Run statistics and plots use only `ok` runs. Statistics include mean, median, sample
standard deviation and minimum/maximum. The pipeline's per-call statistics additionally
include successful API calls from failed or incomplete runs. Both benchmarks exit with
code 1 if any repetition fails or is incomplete.

### Compare runs with boxplots

```sh
uv run python llm-api-benchmark/plot_comparison.py result1 label1 result2 label2
uv run python llm-api-benchmark/plot_comparison.py run1 "Local" run2 "DHBW" run3 "Claude"
uv run python llm-api-benchmark/plot_comparison.py run1 "Modell A" --metric total_s --output comparison.png
```

Provide run IDs with their labels as pairs. Replace `result1`, `result2` etc. with
**only the folder names** under `llm-api-benchmark/results/`, including the `direct_`
prefix for direct runs. You can compare any number of runs (minimum one, no upper limit).

The default metric is `api_s`. PNG files are saved in `llm-api-benchmark/results/`.
Repeating the same plot command overwrites the diagram, not the original measurements.

```sh
uv run python llm-api-benchmark/plot_comparison.py result1 label1 result2 label2 --show
```

Available metrics: `api_s`, `total_s`, `ask_s`, and `verify_s` (pipeline only). The
diagram shows boxes with quartiles, whiskers and the median line, **without mean
markers, individual measurements or outlier markers**. `n` indicates the number of
successful runs used. If a run has no successful measurements, no plot is created.

The same command automatically creates a **separate token graphic** with input, output 
and total-token boxplots. Missing counts are excluded rather than treated as zero. 
Older result folders without usage data still produce the time graphic; rerun the 
benchmarks to collect tokens. `--token-output tokens.png` selects a custom token-graphic path.

### Interpreting a comparison

There is no warm-up: the first request can include connection setup or model loading.
Use the same benchmark type, question and comparable reasoning settings for both
endpoints. Even the fixed direct question can produce different answer lengths and
reasoning workloads; the comparison is response latency, not tokens per second.
Five repetitions provide only a small sample. Increase `--runs` for a more stable
distribution, and report failures alongside the successful-run statistics.

## Layout

```
pipeline.py      entry point: ingest, ask
config.py        shared settings
llm.py           language model adapter
ingest/          parse, clean, chunk
retrieval/       embed, store
answering/       answer with citations
claimcal/        claims, verification, confidence, calibration
data/            questions.txt; corpus/ and runs/ are local and not versioned
docs/            details on single parts
llm-api-benchmark/  direct and pipeline latency benchmarks, boxplot comparison
```

Run all commands from the repository root, modules as `python -m <folder>.<module>`.

## How it works

`ingest` chains five steps as function calls. Each step is a module that can also be run
on its own for debugging.

| Step | Module | What it does |
| --- | --- | --- |
| Parse | `ingest/parse.py` | Extracts text page by page. In PDFs, lines set in a larger font than the body text become markdown headings. |
| Clean | `ingest/clean.py` | Removes page chrome (headers, footers, navigation bars, page numbers), which it recognises as lines recurring on neighbouring pages. Turns each slide into a titled section and merges the steps of an animated slide. |
| Chunk | `ingest/chunker.py` | Splits sections into chunks of at most 480 tokens of the embedding model, with a 50-token overlap, and merges very small neighbouring slides. Each chunk carries document, heading path, page range and a content-hash id. |
| Embed | `retrieval/embedder.py` | Encodes chunks with `multilingual-e5-small`. |
| Store | `retrieval/store.py` | Writes chunks and vectors to the index. |

`ask` embeds the question with the same model, takes the five most similar chunks,
builds the prompt (`answering/answer.py`) and calls the language model through `llm.py`.

Two modules isolate what is expected to change: `retrieval/store.py` is the only code that knows
the index layout, and `llm.py` is the only code that knows a provider API.

### Index layout

```
index/
  chunks.json       one object per chunk: id, doc, path, pages, text, embed_text
  embeddings.npy    one row per chunk, in the same order
  meta.json         embedding model, vector dimension, content hash per document
```

An index is bound to one embedding model. Writing to it with another model is refused,
because vectors of different models are not comparable.

### Settings

Shared settings are loaded from `.env` via `config.py` (embedding model, index directory,
language model). Thresholds of a single step are constants at the top of its module, for
example `MAX_TOKENS` and `OVERLAP` in `ingest/chunker.py` or `MIN_RUN` in `ingest/clean.py`.

### Confidence scoring

`ask --verify` follows CLAIM-CAL (Pal 2026): it splits the answer into atomic claims, checks
each against its cited sources with several probes, and turns the verdicts into a
confidence. Modules, collection of labelled answers and calibration are described in
[docs/claim-cal.md](docs/claim-cal.md).

## Known limitations

- Scanned PDFs without a text layer yield no text; there is no OCR.
- PowerPoint files are not supported; export them to PDF.
- Titles are recognised by font size. A title in bold type of the same size as the body
  text is not recognised; the first line below the page header is used instead.
- A document is identified by its file name without the extension. Two files with the
  same name in different directories overwrite each other in the index.
- There is no command to remove a document from the index.
