from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from app import (
    REQUIRED_COLUMNS,
    assess_bug,
    assess_bugs_batch,
    bug_payload,
    build_unique_dataframe,
    clean_bug_df,
    compute_analysis_metrics,
    confirm_duplicate,
    confirm_duplicates_batch,
    filter_unique_bugs,
    find_candidate_pairs,
    find_cross_module_similar_pairs,
    parse_json_object,
    representative_index,
    title_similarity,
    union_duplicates,
    validate_bug_csv,
)


def base_row(bug_id, module, title, steps="Open page and click Save", severity="High", reported_on="2026-01-01"):
    return {
        "bug_id": bug_id,
        "module": module,
        "reported_on": reported_on,
        "title": title,
        "steps": steps,
        "reporter_severity": severity,
    }


class FakeGroqClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

        class Completions:
            def __init__(self, outer):
                self.outer = outer

            def create(self, **kwargs):
                idx = min(self.outer.calls, len(self.outer.responses) - 1)
                self.outer.calls += 1
                content = self.outer.responses[idx]
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )

        self.chat = SimpleNamespace(completions=Completions(self))


def test_required_columns_validation():
    valid, error = validate_bug_csv(pd.DataFrame([base_row("1", "Login", "Login fails")]))
    assert valid
    assert error == ""


def test_empty_csv_validation():
    valid, error = validate_bug_csv(pd.DataFrame())
    assert not valid
    assert "empty" in error.lower()


def test_missing_columns_validation():
    valid, error = validate_bug_csv(pd.DataFrame([{"bug_id": "1"}]))
    assert not valid
    assert "Missing required columns" in error


def test_invalid_severity_validation():
    row = base_row("1", "Login", "Login fails", severity="Urgent")
    valid, error = validate_bug_csv(pd.DataFrame([row]))
    assert not valid
    assert "Invalid" in error


def test_missing_severity_validation():
    row = base_row("1", "Login", "Login fails", severity="")
    valid, error = validate_bug_csv(pd.DataFrame([row]))
    assert not valid
    assert "reporter_severity" in error


def test_identical_titles_different_modules_not_candidates():
    df = pd.DataFrame([
        base_row("1", "Login", "Page crashes"),
        base_row("2", "Cart", "Page crashes"),
    ])
    assert find_candidate_pairs(df, 0.72) == []
    blocked = find_cross_module_similar_pairs(df, 0.72)
    assert len(blocked) == 1
    assert blocked[0]["Bug A"] == "1"
    assert blocked[0]["Bug B"] == "2"


def test_empty_steps_still_candidates_when_title_matches():
    df = pd.DataFrame([
        base_row("1", "Login", "Login button not working", ""),
        base_row("2", "Login", "Login button not working", ""),
    ])
    candidates = find_candidate_pairs(df, 0.72)
    assert len(candidates) == 1


def test_title_similarity_is_bounded():
    assert 0 <= title_similarity("A", "B") <= 1
    assert title_similarity("Same title", "Same title") == 1


def test_duplicate_groups_keep_only_confirmed_pairs():
    df = pd.DataFrame([
        base_row("1", "Login", "Login fails"),
        base_row("2", "Login", "Login fails again"),
        base_row("3", "Cart", "Cart fails"),
    ])
    groups = union_duplicates(df, [(0, 1)])
    assert sorted(groups[0]) == [0, 1]


def test_module_safeguard_at_union_stage():
    df = pd.DataFrame([
        base_row("1", "Login", "Page crashes"),
        base_row("2", "Cart", "Page crashes"),
    ])
    assert union_duplicates(df, [(0, 1)]) == []


def test_required_column_contract():
    assert REQUIRED_COLUMNS == [
        "bug_id", "module", "reported_on", "title", "steps", "reporter_severity"
    ]


def test_clean_bug_df_removes_nan_and_normalizes_columns():
    raw = pd.DataFrame([{
        " Bug_ID ": " BUG-1 ",
        "MODULE": " login ",
        "Reported_On": "2026-01-01",
        "Title": " Crash ",
        "Steps": float("nan"),
        "Reporter_Severity": " critical ",
    }])
    cleaned = clean_bug_df(raw)
    assert cleaned.loc[0, "bug_id"] == "BUG-1"
    assert cleaned.loc[0, "steps"] == ""
    assert cleaned.loc[0, "reporter_severity"] == "Critical"


def test_parse_json_object_handles_fences_and_prose():
    fenced = "```json\n{\"duplicate\": true, \"reason\": \"Same error\"}\n```"
    assert parse_json_object(fenced)["duplicate"] is True

    wrapped = "Here is the JSON result:\n{\"ai_severity\": \"High\", \"justification\": \"Blocks checkout\"}\nThank you."
    assert parse_json_object(wrapped)["ai_severity"] == "High"

    with pytest.raises(ValueError):
        parse_json_object("")


def test_bug_payload_excludes_reporter_severity_and_date():
    payload = bug_payload(base_row("BUG-1", "Login", "Fails", steps=float("nan"), severity="Critical"))
    assert set(payload.keys()) == {"bug_id", "module", "title", "steps"}
    assert payload["steps"] == ""


def test_confirm_duplicate_blocks_cross_module_without_calling_ai():
    client = FakeGroqClient(['{"duplicate": true, "reason": "Should never be called"}'])
    result = confirm_duplicate(
        client,
        base_row("1", "Login", "Page crashes"),
        base_row("2", "Cart", "Page crashes"),
    )
    assert result["duplicate"] is False
    assert client.calls == 0


def test_confirm_duplicate_same_module_parses_ai_decision():
    client = FakeGroqClient(['{"duplicate": true, "reason": "Identical reset flow failure"}'])
    result = confirm_duplicate(
        client,
        base_row("1", "Login", "Cannot login after reset"),
        base_row("2", "Login", "Cannot login after reset again"),
    )
    assert result["duplicate"] is True
    assert "reset" in result["reason"].lower()
    assert client.calls == 1


def test_confirm_duplicates_batch_falls_back_on_malformed_json():
    df = clean_bug_df(pd.DataFrame([
        base_row("1", "Login", "Login fails"),
        base_row("2", "Login", "Login fails again"),
    ]))
    client = FakeGroqClient([
        "not valid json at all",
        '{"duplicate": true, "reason": "Fallback single-pair confirmed"}',
    ])
    dup_pairs, decisions, warnings = confirm_duplicates_batch(client, df, [(0, 1, 0.91)])
    assert dup_pairs == [(0, 1)]
    assert decisions[0]["AI duplicate"] == "Yes"
    assert len(warnings) == 1


def test_assess_bug_and_batch_fallback():
    client = FakeGroqClient([
        '{"ai_severity": "InvalidLevel", "justification": "Affects payment"}',
        "Developer summary text.",
    ])
    res = assess_bug(client, base_row("1", "Payments", "Double charge", severity="Critical"))
    assert res["ai_severity"] == "Critical"
    assert res["developer_summary"] == "Developer summary text."

    bugs = [base_row("1", "Payments", "Double charge", severity="High")]
    bad_client = FakeGroqClient(["bad json", '{"ai_severity": "Critical", "justification": "Money loss"}', "Fix idempotency"])
    batch_res, warnings = assess_bugs_batch(bad_client, bugs)
    assert batch_res["1"]["ai_severity"] == "Critical"
    assert len(warnings) == 1


def test_representative_and_unique_dataframe_and_filters():
    df = clean_bug_df(pd.DataFrame([
        base_row("BUG-1", "Login", "Login fails", steps="", severity="Low", reported_on="2026-01-01"),
        base_row("BUG-2", "Login", "Login fails again", steps="Click login", severity="High", reported_on="2026-01-02"),
        base_row("BUG-3", "Cart", "Cart crash", steps="Refresh", severity="Medium", reported_on="2026-01-03"),
    ]))
    groups = [[0, 1]]
    assert representative_index(groups[0], df) == 0

    assessments = {
        "BUG-1": {"ai_severity": "Critical", "severity_justification": "Blocks sign-in", "developer_summary": "Auth summary"},
        "BUG-3": {"ai_severity": "Medium", "severity_justification": "UI error", "developer_summary": "Cart summary"},
    }
    unique_df = build_unique_dataframe(df, groups, assessments)
    assert len(unique_df) == 2
    assert unique_df.iloc[0]["bug_id"] == "BUG-1"
    assert unique_df.iloc[0]["Duplicate Count"] == 2
    assert unique_df.iloc[0]["Merged Bug IDs"] == "BUG-2"
    assert unique_df.iloc[0]["Severity Shift"] == "Upgraded"

    filtered = filter_unique_bugs(unique_df, ["Login"], ["Critical"], [], True, "auth")
    assert len(filtered) == 1
    assert filtered.iloc[0]["bug_id"] == "BUG-1"

    metrics = compute_analysis_metrics(df, unique_df, groups, [{"AI duplicate": "Yes"}], [])
    assert metrics["total_reports"] == 3
    assert metrics["unique_bugs"] == 2
    assert metrics["duplicates_merged"] == 1


def test_sample_csv_meets_assignment_requirements():
    sample_path = Path(__file__).resolve().parent / "data" / "bug_reports.csv"
    df = pd.read_csv(sample_path)
    valid, error = validate_bug_csv(df)
    assert valid, error
    assert len(df) >= 100
    cleaned = clean_bug_df(df)
    assert cleaned["steps"].eq("").any()
    assert len(find_cross_module_similar_pairs(cleaned, 0.72)) >= 1
