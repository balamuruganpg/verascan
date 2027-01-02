<p align="center">
  <img src="screenshots/verascan-banner.svg" alt="Verascan — Know what overlaps. See the evidence." width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/verascan/"><img src="https://img.shields.io/pypi/v/verascan?color=111111&amp;label=PyPI" alt="Latest published PyPI version"></a>
  <a href="https://github.com/balamuruganpg/verascan/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush"><img src="https://github.com/balamuruganpg/verascan/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push" alt="Continuous integration on main"></a>
  <a href="https://pypi.org/project/verascan/"><img src="https://img.shields.io/badge/Python-3.9%2B-444444" alt="Python 3.9 and later; dashboard requires Python 3.11 and later"></a>
  <a href="https://github.com/balamuruganpg/verascan/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-444444" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#nvidia-gpu-audits">GPU audits</a> ·
  <a href="#the-report-workspace">Dashboard</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="https://github.com/balamuruganpg/verascan/blob/main/CHANGELOG.md">Changelog</a>
</p>

# Verascan

**Find training–evaluation overlap. Investigate every match. Share the evidence.**

Verascan detects exact duplicates, shared passages, near-duplicates and semantic
overlap between training data and evaluation examples. Use it to check dataset
splits, audit public benchmarks, inspect matching text, and export reviewable
reports before trusting an evaluation result.

**0.6.0 brings dedicated NVIDIA CUDA auditing, PDF reports, and a local dashboard
with black and white themes.** JSON remains the machine-readable record behind
the reporting workflow.

![Verascan dark dashboard showing the contamination status and audit overview](screenshots/dashboard-overview.jpg)

*Dashboard demo with five planted matches. The percentage illustrates the demo
dataset; it is not a measurement of a public training corpus.*

## From datasets to evidence

![Load datasets, compare for overlap, and review PDF, JSON and dashboard reports](screenshots/audit-workflow.svg)

| Task | What you get |
| --- | --- |
| **Check existing splits** | Exact, n-gram, fuzzy and semantic detection with source row indices and scores. |
| **Audit benchmarks** | Compare training data against MMLU, GSM8K and HumanEval presets. |
| **Use NVIDIA CUDA** | Batched CUDA embeddings, GPU-preferred FAISS indexing, device diagnostics and row limits. |
| **Review the evidence** | Searchable pairs, method/benchmark/score filters, side-by-side text and word differences. |
| **Share results** | Multi-page PDF reports and JSON exports; legacy self-contained HTML is also supported. |
| **Prepare cleaner data** | Export flagged or cleaned evaluation rows, or create splits while filtering detected overlap. |

## Quick start

Install the dashboard workflow on **Python 3.11+**:

```bash
pip install "verascan[dashboard]"
```

Run a small check and save both report formats:

```python
import verascan

report = verascan.check(
    train=["The capital of France is Paris.", "A separate training example."],
    eval=["The capital of France is Paris.", "An unseen evaluation example."],
    methods=["exact", "fuzzy"],
)

print(report.summary())
report.to_pdf("report.pdf")
report.to_json("report.json")
```

Open the report workspace:

```bash
verascan dashboard report.json
```

Or explore all the review tools with five planted pairs, without running an audit:

```bash
verascan dashboard report.json --demo
```

Demo mode uses separate sample data and leaves your report unchanged. The server
runs locally on `127.0.0.1`; stop it with **Ctrl+C**.

## The report workspace

Start with the contamination rate, then follow the result down to individual text
pairs. The rate counts **unique flagged evaluation examples**, not matching pairs.
Exact flagged/total counts appear alongside the percentage.

### Black or white. The same evidence.

Use **Light mode** in the header to change themes. Your filters and selected pair
stay in place. Status uses green, amber or red; charts, controls and text review
stay monochrome.

<table width="100%">
  <thead><tr><th>Dark theme</th><th>Light theme</th></tr></thead>
  <tbody><tr>
    <td width="50%"><a href="screenshots/screencapture-127-0-0-1-8501-2026-11-04-18_23_11.png"><img src="screenshots/screencapture-127-0-0-1-8501-2026-11-04-18_23_11.png" alt="Full-page Verascan dark-theme dashboard with planted matches, charts, filters and text comparison" width="100%"></a></td>
    <td width="50%"><a href="screenshots/screencapture-127-0-0-1-8501-2026-11-04-18_19_33.png"><img src="screenshots/screencapture-127-0-0-1-8501-2026-11-04-18_19_33.png" alt="Full-page Verascan light-theme dashboard showing the same planted matches and review tools" width="100%"></a></td>
  </tr></tbody>
</table>

*Full-page demo captures. Open either image to inspect it at full resolution.*

### Understand where matches come from

Method and benchmark charts appear when a report contains matches. Clean reports
show a completion panel and audit scope instead of empty charts.

![Matching pairs grouped by detection method and benchmark in the dashboard](screenshots/dashboard-charts.jpg)

The status labels are display categories: **Clean = 0%**, **Low < 5%**, and
**High ≥ 5%**. They are not statistical confidence estimates. Percentages display
up to six decimal places, using scientific notation for smaller nonzero rates.
A rate that would round to 100% but is not the whole evaluation set keeps extra
digits instead of printing 100.0%.

### Inspect a pair, not just a number

Filter by method, benchmark and minimum similarity; search the training and
evaluation text literally. Review 25 pairs per page, select a pair, and compare
its original text side by side. Strikethrough identifies words removed from
training text; underline identifies words added in evaluation text.

![Filtered semantic match with its score, benchmark, side-by-side source text and word-level differences](screenshots/dashboard-match-review.jpg)

*Demo evidence. Similarity is a reason to investigate a pair, not proof that a
model was trained on an evaluation example.*

## Installation options

The core package supports **Python 3.9+**. The optional dashboard requires
**Python 3.11+**. PDF export is included in the core installation.

| Install | Includes |
| --- | --- |
| `pip install verascan` | Core matching, dataset splitting, PDF, JSON and HTML export. |
| `pip install "verascan[semantic]"` | Sentence-transformer embeddings and FAISS-CPU. |
| `pip install "verascan[hf]"` | Hugging Face datasets by name or Dataset object. |
| `pip install "verascan[all]"` | CPU semantic and Hugging Face extras. |
| `pip install "verascan[gpu]"` | CUDA audit dependencies and Hugging Face support. |
| `pip install "verascan[dashboard]"` | The local Streamlit report workspace. |
| `pip install "verascan[gpu,dashboard]"` | GPU auditing and the dashboard workflow. |

The `all` extra covers CPU semantic and Hugging Face support; GPU and dashboard
extras are selected separately.

## NVIDIA GPU audits

GPU auditing requires an NVIDIA driver and a **CUDA-enabled PyTorch build**.
Choose the build for your OS and driver using the
[official PyTorch installer](https://pytorch.org/get-started/locally/).
Installing the GPU extra alone does not replace an existing CPU-only PyTorch build.

```bash
pip install "verascan[gpu,dashboard]"
```

For example, on the tested Windows/Python 3.11 setup with a compatible NVIDIA
driver, PyTorch 2.8 with CUDA 12.6 can be selected explicitly:

```powershell
python -m pip install "torch==2.8.0+cu126" --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Use the [official version instructions](https://pytorch.org/get-started/previous-versions/)
when choosing a different PyTorch or CUDA version.

### Run a controlled benchmark audit

```bash
verascan gpu --train imdb --benchmarks mmlu,gsm8k --column text --device cuda --batch-size 64 --max-train 2000 --max-eval 200 --output report.pdf --output-json report.json
verascan dashboard report.json
```

Or use the Python API:

```python
import verascan

report = verascan.gpu_audit(
    train="imdb",
    benchmarks=["mmlu", "gsm8k", "humaneval"],
    column="text",
    device="cuda",
    batch_size=64,
    max_train=2000,
    max_eval=200,
)
report.to_pdf("report.pdf")
report.to_json("report.json")
```

- The command prints the device, CUDA runtime and free/total memory before loading data.
- Embedding, indexing and search run in batches with progress bars. The GPU default
  is **256**; lower `--batch-size` when device memory is limited.
- `--max-train` bounds training rows; `--max-eval` bounds rows **per benchmark**.
  Without limits, the GPU path uses the full training split.
- GPU audits use semantic matching and retain up to **10 nearest training
  neighbors per evaluation row**, filtered by `--threshold` (default `0.85`).
- `--device cuda:N`, `--train-split`, `--benchmark-split`, `--config` and
  `--model-name` control the device, dataset partitions and embedding model.
- `--no-progress` disables progress bars. Dataset text, the index and retained
  matches must still fit memory; batching does not make total memory unbounded.

### FAISS platform behavior

| Environment | Embeddings | Index |
| --- | --- | --- |
| Compatible FAISS-GPU installation | NVIDIA CUDA | GPU preferred; CPU fallback after index failure. |
| Windows or another platform using FAISS-CPU | NVIDIA CUDA | CPU index with one clear availability notice. |
| CUDA unavailable or CPU-only PyTorch | Audit stops with an installation diagnostic. | No silent CPU embedding fallback. |

The GPU extra selects `faiss-gpu` on Linux x86-64 and `faiss-cpu` on other
platforms. If a compatible Linux wheel is unavailable, follow the
[FAISS installation instructions](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)
for a suitable GPU build, then install the remaining dependencies in that
environment. Do not install FAISS-CPU and FAISS-GPU together: both provide `faiss`.

For CUDA embeddings with a CPU index, `verascan[semantic,hf]` plus CUDA-enabled
PyTorch is also supported. A missing or failed GPU index never moves embeddings
off CUDA. Existing CPU `check`, `audit` and `split` paths remain available.

## PDF, JSON and cleaned data

PDF reports include a cover with the rate, dataset sizes, methods and benchmarks;
a paginated match index; and highlighted word-level differences. JSON preserves
the results for automation and the dashboard.

```python
report.to_pdf("report.pdf")
report.to_json("report.json")

cleaned = report.cleaned_eval()
flagged = report.contaminated_eval()
report.to_cleaned("eval-cleaned.jsonl")
report.to_contaminated("eval-flagged.jsonl")
```

Cleaned, flagged and split DataFrames preserve repeated metadata column labels
and retain exact integers beside nulls. The text column must identify a single
column. JSON and JSONL dataset exports require unique column labels. Labels that
stay distinct in Python but share a JSON key, such as `"1"` and `1`, are
repeated labels: the export raises `ValueError` before it opens the destination,
and the previous file stays in place. CSV export keeps those columns. The
original string column keeps its header, so reloading it returns the text that
was scored, and the other column is written under a distinct header such as
`1 [int]`. CSV exports with unique headers can be reloaded with long text
fields intact.

A dataset value nested too deeply raises `ValueError` (`Dataset value is nested
too deeply.`) before a cleaned, flagged, or split export opens any destination.
A `Decimal` that is not a finite JSON number does the same. A finite `Decimal`
is written as the JSON number `float(value)`, with the same full precision as
a Python float of those digits. CSV still writes the original decimal text.
Non-finite Python and NumPy floats are still written as JSON null.

The legacy self-contained HTML export remains available through
`report.to_html("report.html")`. PDF and the JSON dashboard are the primary
reporting workflows.

HTML and PDF diffs keep shared words unmarked across optional separators and
when equally short edit paths exist. PDF diffs place an omission marker for an
undrawable tab in its aligned gap, including at text edges and when the tab
appears on either side. HTML benchmark filters distinguish original labels
even when omission markers make them look identical.

Bundled DejaVu fonts cover Latin, Greek and Cyrillic. Review scripts requiring
additional fonts or shaping in the dashboard or original JSON.

## CPU checks and benchmark presets

```bash
# Compare existing training and evaluation files.
verascan check --train train.jsonl --eval eval.jsonl --methods exact,fuzzy --output report.pdf --output-json report.json

# Audit against public benchmark presets.
verascan audit --train imdb --benchmarks mmlu,gsm8k --output report.pdf --output-json report.json

# Fail a CI job when contamination exceeds 1%.
verascan check --train train.jsonl --eval eval.jsonl --fail-above 0.01
```

`--output-json` accepts a `.json` path alongside a PDF or HTML report. The CLI
rejects an empty argument or a path with a different suffix before scanning.

| Method | Detects | Optional dependency |
| --- | --- | --- |
| `exact` | Normalized verbatim duplicates. Invisible marks, unusual spaces, typographic and script-specific punctuation (curly quotes, guillemets, dashes and the minus sign, Arabic and CJK commas and full stops, the Arabic question mark and decimal and thousands separators, ornate, white, double angle and tortoise shell brackets, colon, asterisk, caret, tilde, plus, minus, arrowhead, reversed question mark, low comma quotation ornament, spacing acute, solidus, reverse solidus and vertical line lookalikes), mapped lookalike letters (including Latin small capitals, Coptic, Lisu and negative circled letters), decoration marks (Arabic tatweel and harakat, combining overlays, underlines and enclosures), and decimal digits in any script fold, including when the same mark appears between words and inside a word. Mapped lookalikes also fold when accented. | Core installation. |
| `ngram` | Shared word passages, with 13-word grams by default. Mixed separators are resolved on either side of a pair, including next to changed words. Grams that appear in too many training rows are dropped. The score is the fraction of evaluation windows that share a retained gram, and an incomplete overlap stays below 1. | Core installation. |
| `fuzzy` | Near-duplicates using MinHash Jaccard estimates, including texts with mixed separators and substantive edits. | Core installation. |
| `semantic` | Similar meaning using normalized sentence embeddings and FAISS search. A verbatim passage of at least six model tokens and two lexical words inside a longer document scores 0.9999. One inserted, substituted, or swapped word, an interior deletion, and a passage split into pieces of at least two words stay at or above the threshold up to that cap. The same cap applies to exchanged blocks and passages with brackets, a short trailing comment, or a changed underscore separator. A score of 1.0 means the passages agree. | `semantic` extra. |

Exact, fuzzy and n-gram matching fold canonically equivalent dotted I even
when optional separators interrupt a sequence of combining marks. N-grams
and report diffs retain meaningful numeric punctuation inside wrappers such
as `¡25-!` and `¿25.?`. They treat `«25-».` and `«25-»` as the same numeric
token. Semantic matching accepts trailing comments of up to two words in
forms such as `#note here` and `# note here`.

For offline benchmark examples, `verascan audit --synthetic` uses small synthetic
stand-ins. It does not measure contamination against the actual public benchmarks.

## Python API

### Flexible inputs

Inputs can be string lists, row dictionaries, pandas DataFrames, CSV, JSONL, or JSON
paths, Hugging Face Dataset objects, or dataset names with the `hf` extra.

```python
import verascan

report = verascan.check(
    train="imdb",
    eval="imdb",
    train_split="train[:1000]",
    eval_split="test[:200]",
    column="text",
    methods=["exact", "fuzzy"],
)

audit_report = verascan.audit(
    train="imdb",
    benchmarks=["mmlu", "gsm8k"],
    methods=["exact", "fuzzy"],
    split="train[:2000]",
)
```

Splits and configs (`split`, `train_split`, `eval_split`, `config`, `train_config`,
`eval_config`) apply only to dataset names. Passing one with a local file or in-memory
data raises `ValueError` instead of scanning every row.

### Build splits while filtering overlap

```python
import verascan

train, eval_set = verascan.split(
    data="data.jsonl",
    eval_size=0.2,
    methods=["exact", "fuzzy"],
    threshold=0.85,
    seed=42,
    move_to="train",  # Move detected overlap to train, or use "drop".
    output_train="train.jsonl",
    output_eval="eval.jsonl",
)
```

```bash
verascan split --input data.jsonl --eval-size 0.2 --output-train train.jsonl --output-eval eval.jsonl
```

### Inspect results programmatically

```python
report.contamination_rate  # Fraction of evaluation examples flagged.
report.formatted_contamination_rate  # Display percentage, including small nonzero rates.
report.matches  # MatchRecord objects with text, indices, score and method.
report.flagged(min_score=0.9)  # Matching pairs meeting a score cutoff.
print(report.summary())  # summary() returns text without printing itself.
payload = report.to_dict()

audit_report.benchmark_counts  # Unique flagged examples by benchmark.
audit_report.by_benchmark()  # Matching pairs grouped by benchmark.
```

Each `MatchRecord` has `eval_index`, `train_index`, `eval_text`, `train_text`,
`score` and `method`. Both fuzzy and semantic matches also carry
`raw_score`, the unrounded value used by `report.flagged(min_score=...)` and
the dashboard minimum-similarity filter. HTML, PDF, and dashboard labels show
that value with enough digits to recover the cutoff. Reports without
`raw_score` use their saved `score`. JSON audit exports also associate matches
with benchmarks.

## Interpreting the result

- **Similarity is evidence to review.** Scores are method-specific: exact matches
  score `1.0`; fuzzy matching uses Jaccard similarity; semantic matching uses
  cosine similarity. Identical semantic inputs meet a cutoff of `1.0`.
  A verbatim passage inside a longer document scores `0.9999` when it meets the
  six-token and two-lexical-word minimum. A word qualifies only if its letters
  or digits emit model tokens. This rule also applies to bracketed passages
  and split-passage pieces.
  A five-token verbatim span uses the embedding score.
- **A clean report has a scope.** It applies to the supplied examples, methods,
  model and threshold. It does not prove that a larger corpus has no leakage.
- **Short text changes detection behavior.** Word n-gram matching needs at least
  `ngram_n` words after removing Unicode punctuation-only tokens. An n-gram-only
  split reports separate rates for short verbatim copies, short near-copies,
  and overlap affected by the gram frequency cap. The fuzzy engine falls back
  to exact matching on very short text.
- **The default embedding model targets English.** Choose a suitable multilingual
  `model_name` when comparing other languages.
- **Control large runs.** HF split slices can bound loading; local files and dataset
  objects may be materialized before limits are applied. GPU fallback can re-encode
  training batches when rebuilding a CPU index.

## Development

```bash
git clone https://github.com/balamuruganpg/verascan.git
cd verascan
pip install -e ".[all,dev]"
pytest tests/ -v --tb=short
ruff check .
ruff format --check .
mypy src/
python -m build
```

Package builds use this README for the PyPI long description, converting local
`screenshots/` image links to absolute GitHub URLs. Push the referenced image
files to GitHub before publishing a release so PyPI can retrieve them.

## License

Verascan is released under the [MIT license](https://github.com/balamuruganpg/verascan/blob/main/LICENSE).
