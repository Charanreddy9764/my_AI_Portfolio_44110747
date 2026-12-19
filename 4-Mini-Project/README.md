# Bug Report Deduplicator & Prioritizer

AI-42 mini project built with Streamlit, Pandas, and Groq.

## Problem

QA teams receive many overlapping bug exports. This app validates uploaded bug reports, identifies likely duplicates, prevents cross-module duplicates, assigns AI severities, and produces a prioritized list of unique bugs.

## Dataset

The sample CSV at `data/bug_reports.csv` is synthetic and contains 112 rows. It includes all required fields:
`bug_id`, `module`, `reported_on`, `title`, `steps`, and `reporter_severity`.
No real personal or confidential data is included.

## AI workflow

1. Pandas cleans, validates, and normalizes the CSV (preserving original `reporter_severity` and removing `NaN` values).
2. Python uses `difflib.SequenceMatcher` to generate title-similarity candidates only within the same module, while logging cross-module similar-title pairs blocked by Python.
3. Groq receives only minimal bug fields (`bug_id`, `module`, `title`, `steps`) in small batches (with single-item fallback) to decide whether each same-module pair is a true duplicate.
4. Python enforces the module rule both before and after AI output and during union-find grouping.
5. Groq assigns an independent AI severity and writes a developer-ready summary for each representative unique bug.
6. Pandas computes all metrics, breakdowns, and filters, ranks unique bugs from Critical to Low, and prepares downloadable CSV exports.

## Model

Groq model: `openai/gpt-oss-20b` (default, with `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` selectable in the sidebar; JSON Object Mode enabled where required)

Prompts are stored in `prompts/`:
- `duplicate_prompt.txt`
- `severity_prompt.txt`
- `summary_prompt.txt`
- `batch_duplicate_prompt.txt`
- `batch_assess_prompt.txt`

## Setup

```bash
python -m pip install -r requirements.txt
cp .env.example .env
# Add your own GROQ_API_KEY to .env
streamlit run app.py
```

For Streamlit Community Cloud, add `GROQ_API_KEY` under App Settings > Secrets.

## Tests

```bash
python -m pytest test_app.py -q
```

Test results and the one prompt improvement/re-test are recorded in `test-log.md`.

## Responsible AI

- The reporter and AI severity remain separate columns.
- Cross-module duplicate decisions are blocked in Python.
- Users should manually review AI duplicate decisions.
- Only uploaded bug text is sent to the model, with no whole-CSV prompt ingestion.
- API errors and malformed AI JSON are shown clearly in the UI.

## Live app

Deploy `app.py` to Streamlit Community Cloud and add the live link here before submission:
`https://mini-project-hvblappjqotmdgb9egz7oat.streamlit.app/`
