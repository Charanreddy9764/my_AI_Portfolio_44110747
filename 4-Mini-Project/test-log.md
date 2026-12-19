# Test Log

## Baseline & expanded test runs

Test framework: `pytest` (`python -m pytest test_app.py -v`)

| # | Test input | Expected | Result |
|---|---|---|---|
| 1 | Valid bug CSV | Pass validation | Pass |
| 2 | Empty CSV | Clear empty-file error | Pass |
| 3 | Missing required columns | Clear missing-column error | Pass |
| 4 | Invalid severity | Clear invalid-severity error | Pass |
| 5 | Missing severity | Clear missing-severity error | Pass |
| 6 | Identical titles in Login and Cart | No same-module candidate; logged in cross-module block list | Pass |
| 7 | Identical title with empty steps | Candidate pair formed, then AI decides | Pass |
| 8 | Similarity function | Bounded scores from 0 to 1 | Pass |
| 9 | Confirmed pair | Grouped as duplicates | Pass |
| 10 | Forced cross-module pair at union stage | Python removes it | Pass |
| 11 | Required column contract | Exact required schema | Pass |
| 12 | DataFrame cleaning (`clean_bug_df`) | Normalizes headers, strips text, replaces NaN safely | Pass |
| 13 | JSON parser (`parse_json_object`) | Parses fenced/prose-wrapped JSON; rejects empty text | Pass |
| 14 | Minimal AI payload (`bug_payload`) | Sends only `bug_id`, `module`, `title`, `steps` | Pass |
| 15 | Cross-module `confirm_duplicate` | Blocked in Python with zero Groq calls | Pass |
| 16 | Same-module `confirm_duplicate` | Parses AI decision and reason | Pass |
| 17 | Batch duplicate fallback | Falls back to single-pair call on malformed batch JSON | Pass |
| 18 | Severity & batch assessment fallback | Falls back cleanly on invalid severity or malformed batch JSON | Pass |
| 19 | Representative selection, filtering, and Pandas metrics | Picks earliest report, computes shift, filters accurately | Pass |
| 20 | Sample CSV (`data/bug_reports.csv`) | 112 rows, valid schema, empty-steps & cross-module edge cases present | Pass |

## Prompt improvement

The initial duplicate prompt used one generic instruction to classify duplicate pairs. I changed it to explicitly require behavioral/steps evidence and state that an empty steps field alone is insufficient. This is a **single prompt change**. Re-running the unit test suite produced 20/20 passes. Live Groq testing on `data/bug_reports.csv` confirmed accurate separation of same-module near-miss defects (e.g., `BUG-0025` vs `BUG-0026` rejected as non-duplicates) while grouping true duplicates and blocking cross-module pairs in Python.
