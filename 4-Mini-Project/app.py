from __future__ import annotations

import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = BASE_DIR / "prompts"
SAMPLE_CSV_PATH = BASE_DIR / "data" / "bug_reports.csv"

REQUIRED_COLUMNS = [
    "bug_id",
    "module",
    "reported_on",
    "title",
    "steps",
    "reporter_severity",
]
AI_BUG_FIELDS = ("bug_id", "module", "title", "steps")
SEVERITY_ORDER = ["Critical", "High", "Medium", "Low"]
SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}

MODEL_NAME = "openai/gpt-oss-20b"
AVAILABLE_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]


def load_prompt(filename: str) -> str:
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8")


DUPLICATE_PROMPT = load_prompt("duplicate_prompt.txt")
SEVERITY_PROMPT = load_prompt("severity_prompt.txt")
SUMMARY_PROMPT = load_prompt("summary_prompt.txt")
BATCH_DUPLICATE_PROMPT = load_prompt("batch_duplicate_prompt.txt")
BATCH_ASSESS_PROMPT = load_prompt("batch_assess_prompt.txt")


def get_groq_key() -> str:
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = ""
    return str(key or os.getenv("GROQ_API_KEY", "")).strip()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]
    return df


def clean_bug_df(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    df = df.loc[:, REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        series = df[column]
        df[column] = series.where(series.notna(), "").astype(str).str.strip()
    df["reporter_severity"] = df["reporter_severity"].str.title()
    return df.reset_index(drop=True)


def validate_bug_csv(df: pd.DataFrame) -> tuple[bool, str]:
    if df is None or df.empty:
        return False, "The uploaded CSV is empty."

    normalized = normalize_columns(df)
    missing = [column for column in REQUIRED_COLUMNS if column not in normalized.columns]
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"

    cleaned = clean_bug_df(normalized)
    if cleaned["bug_id"].eq("").all():
        return False, "The bug_id column has no values."

    if cleaned["bug_id"].eq("").any() or cleaned["module"].eq("").any() or cleaned["title"].eq("").any():
        return False, "Every row must have non-empty bug_id, module, and title values."

    valid_severities = set(SEVERITY_RANK)
    empty_severity = cleaned["reporter_severity"].eq("").any()
    invalid = sorted(set(cleaned["reporter_severity"]) - valid_severities)
    invalid = [value for value in invalid if value]
    if invalid:
        return False, f"Invalid reporter_severity values: {', '.join(invalid)}. Expected Low, Medium, High, or Critical."
    if empty_severity:
        return False, "Some rows have missing reporter_severity values. Expected Low, Medium, High, or Critical."

    return True, ""


def title_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, str(left).lower().strip(), str(right).lower().strip()).ratio()


def same_module(left_module: Any, right_module: Any) -> bool:
    return str(left_module).strip().lower() == str(right_module).strip().lower()


def find_candidate_pairs(df: pd.DataFrame, threshold: float = 0.72) -> list[tuple[int, int, float]]:
    candidates: list[tuple[int, int, float]] = []
    indices = list(df.index)
    for left_position, left_index in enumerate(indices):
        row1 = df.loc[left_index]
        for right_index in indices[left_position + 1:]:
            row2 = df.loc[right_index]
            if not same_module(row1["module"], row2["module"]):
                continue
            score = title_similarity(row1["title"], row2["title"])
            if score >= threshold:
                candidates.append((left_index, right_index, score))
    return candidates


def find_cross_module_similar_pairs(df: pd.DataFrame, threshold: float = 0.72) -> list[dict[str, Any]]:
    blocked: list[dict[str, Any]] = []
    indices = list(df.index)
    for left_position, left_index in enumerate(indices):
        row1 = df.loc[left_index]
        for right_index in indices[left_position + 1:]:
            row2 = df.loc[right_index]
            if same_module(row1["module"], row2["module"]):
                continue
            score = title_similarity(row1["title"], row2["title"])
            if score >= threshold:
                blocked.append({
                    "Bug A": row1["bug_id"],
                    "Module A": row1["module"],
                    "Bug B": row2["bug_id"],
                    "Module B": row2["module"],
                    "Title A": row1["title"],
                    "Title B": row2["title"],
                    "Similarity": round(score, 3),
                    "Status": "Blocked by Python Module Rule",
                })
    return blocked


def groq_client(api_key: str) -> Any:
    from groq import Groq

    return Groq(api_key=api_key)


def parse_json_object(text: str | None) -> dict[str, Any]:
    if text is None or not str(text).strip():
        raise ValueError("Groq returned an empty response.")

    cleaned = str(text).strip()
    if "```" in cleaned:
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(cleaned[start:end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Response did not contain a valid JSON object.")


def bug_payload(row: dict[str, Any]) -> dict[str, str]:
    return {field: "" if pd.isna(row.get(field, "")) else str(row.get(field, "")).strip() for field in AI_BUG_FIELDS}


def call_groq_chat(
    client: Any,
    messages: list[dict[str, str]],
    model_name: str = MODEL_NAME,
    temperature: float = 0,
    json_mode: bool = False,
    max_retries: int = 4,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if content is None or not str(content).strip():
                raise ValueError("Groq returned an empty message.")
            return str(content).strip()
        except Exception as exc:
            last_exc = exc
            message = str(exc).lower()
            is_retryable = any(token in message for token in ("429", "rate", "timeout", "temporarily", "connection", "502", "503"))
            if not is_retryable or attempt == max_retries - 1:
                raise
            time.sleep(min(2 ** attempt * 2.0, 12.0))
    raise RuntimeError(f"Groq request failed: {last_exc}")


def confirm_duplicate(
    client: Any,
    left: dict[str, Any],
    right: dict[str, Any],
    model_name: str = MODEL_NAME,
) -> dict[str, Any]:
    if not same_module(left.get("module", ""), right.get("module", "")):
        return {"duplicate": False, "reason": "Python module safeguard: modules differ."}

    left_clean = bug_payload(left)
    right_clean = bug_payload(right)
    prompt = DUPLICATE_PROMPT.format(
        left_json=json.dumps(left_clean, ensure_ascii=False),
        right_json=json.dumps(right_clean, ensure_ascii=False),
    )
    content = call_groq_chat(
        client,
        messages=[{"role": "user", "content": prompt}],
        model_name=model_name,
        temperature=0,
        json_mode=True,
    )
    result = parse_json_object(content)
    is_duplicate = bool(result.get("duplicate", False))
    reason = str(result.get("reason", "")).strip() or "No reason supplied by AI."

    if is_duplicate and not same_module(left.get("module", ""), right.get("module", "")):
        is_duplicate = False
        reason = "Python post-AI module safeguard: cross-module duplicate blocked."

    return {"duplicate": is_duplicate, "reason": reason}


def confirm_duplicates_batch(
    client: Any,
    df: pd.DataFrame,
    candidate_pairs: list[tuple[int, int, float]],
    model_name: str = MODEL_NAME,
    chunk_size: int = 6,
    progress_callback: Any = None,
) -> tuple[list[tuple[int, int]], list[dict[str, Any]], list[str]]:
    duplicate_pairs: list[tuple[int, int]] = []
    decisions: list[dict[str, Any]] = []
    warnings: list[str] = []
    total = len(candidate_pairs)
    processed = 0

    for chunk_start in range(0, total, chunk_size):
        chunk = candidate_pairs[chunk_start:chunk_start + chunk_size]
        safe_items: list[dict[str, Any]] = []
        chunk_map: dict[int, tuple[int, int, float]] = {}

        for offset, (left, right, score) in enumerate(chunk):
            pair_id = chunk_start + offset
            left_row = df.loc[left].to_dict()
            right_row = df.loc[right].to_dict()
            if not same_module(left_row["module"], right_row["module"]):
                decisions.append({
                    "Module": left_row["module"],
                    "Bug A": left_row["bug_id"],
                    "Title A": left_row["title"],
                    "Bug B": right_row["bug_id"],
                    "Title B": right_row["title"],
                    "Similarity": round(score, 3),
                    "AI duplicate": "No",
                    "Reason": "Python pre-AI module safeguard: modules differ.",
                })
                continue
            chunk_map[pair_id] = (left, right, score)
            safe_items.append({
                "pair_id": pair_id,
                "left": bug_payload(left_row),
                "right": bug_payload(right_row),
            })

        ai_decisions_by_id: dict[int, dict[str, Any]] = {}
        if safe_items:
            try:
                prompt = BATCH_DUPLICATE_PROMPT.format(
                    pairs_json=json.dumps(safe_items, ensure_ascii=False)
                )
                content = call_groq_chat(
                    client,
                    messages=[{"role": "user", "content": prompt}],
                    model_name=model_name,
                    temperature=0,
                    json_mode=True,
                )
                parsed = parse_json_object(content)
                for item in parsed.get("decisions", []):
                    if isinstance(item, dict) and "pair_id" in item:
                        try:
                            ai_decisions_by_id[int(item["pair_id"])] = item
                        except (TypeError, ValueError):
                            continue
            except Exception as exc:
                warnings.append(f"Batch duplicate check fell back to single-pair mode ({exc}).")

        for pair_id, (left, right, score) in chunk_map.items():
            left_row = df.loc[left].to_dict()
            right_row = df.loc[right].to_dict()
            decision = ai_decisions_by_id.get(pair_id)
            if decision is None:
                try:
                    decision = confirm_duplicate(client, left_row, right_row, model_name=model_name)
                except Exception as exc:
                    warnings.append(f"Pair {left_row['bug_id']} vs {right_row['bug_id']} error: {exc}")
                    decision = {
                        "duplicate": False,
                        "reason": f"AI error during duplicate check: {exc}",
                    }

            is_dup = bool(decision.get("duplicate", False))
            reason = str(decision.get("reason", "")).strip() or "No reason supplied by AI."
            if is_dup and not same_module(left_row["module"], right_row["module"]):
                is_dup = False
                reason = "Python post-AI module safeguard: cross-module duplicate blocked."

            if is_dup:
                duplicate_pairs.append((left, right))

            decisions.append({
                "Module": left_row["module"],
                "Bug A": left_row["bug_id"],
                "Title A": left_row["title"],
                "Bug B": right_row["bug_id"],
                "Title B": right_row["title"],
                "Similarity": round(score, 3),
                "AI duplicate": "Yes" if is_dup else "No",
                "Reason": reason,
            })

        processed = min(chunk_start + len(chunk), total)
        if progress_callback is not None:
            progress_callback(processed, total)

    return duplicate_pairs, decisions, warnings


def fallback_summary(bug: dict[str, Any]) -> str:
    steps = str(bug.get("steps", "")).strip() or "Not provided in report."
    return (
        f"Investigate '{bug.get('title', 'Untitled')}' in {bug.get('module', 'Unknown')} module. "
        f"Reported steps: {steps} "
        f"Validation check: reproduce the reported flow and verify error-free completion."
    )


def assess_bug(
    client: Any,
    bug: dict[str, Any],
    model_name: str = MODEL_NAME,
) -> dict[str, str]:
    clean_bug = bug_payload(bug)
    bug_json = json.dumps(clean_bug, ensure_ascii=False)

    severity_text = SEVERITY_PROMPT.format(bug_json=bug_json)
    severity_raw = call_groq_chat(
        client,
        messages=[{"role": "user", "content": severity_text}],
        model_name=model_name,
        temperature=0,
        json_mode=True,
    )
    severity_result = parse_json_object(severity_raw)
    ai_severity = str(severity_result.get("ai_severity", "")).strip().title()
    if ai_severity not in SEVERITY_RANK:
        ai_severity = str(bug.get("reporter_severity", "Medium")).strip().title()
        if ai_severity not in SEVERITY_RANK:
            ai_severity = "Medium"
    justification = str(severity_result.get("justification", "")).strip() or "AI did not supply a justification."

    summary_text = SUMMARY_PROMPT.format(bug_json=bug_json)
    summary = call_groq_chat(
        client,
        messages=[{"role": "user", "content": summary_text}],
        model_name=model_name,
        temperature=0.2,
        json_mode=False,
    )
    if not summary:
        raise ValueError("Groq returned an empty bug summary.")

    return {
        "ai_severity": ai_severity,
        "severity_justification": justification,
        "developer_summary": summary,
    }


def assess_bugs_batch(
    client: Any,
    bugs: list[dict[str, Any]],
    model_name: str = MODEL_NAME,
    chunk_size: int = 8,
    progress_callback: Any = None,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    results_by_id: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    total = len(bugs)

    for chunk_start in range(0, total, chunk_size):
        chunk = bugs[chunk_start:chunk_start + chunk_size]
        payload = [bug_payload(bug) for bug in chunk]
        batch_map: dict[str, dict[str, Any]] = {}

        try:
            prompt = BATCH_ASSESS_PROMPT.format(bugs_json=json.dumps(payload, ensure_ascii=False))
            raw = call_groq_chat(
                client,
                messages=[{"role": "user", "content": prompt}],
                model_name=model_name,
                temperature=0.1,
                json_mode=True,
            )
            parsed = parse_json_object(raw)
            for item in parsed.get("assessments", []):
                if isinstance(item, dict) and item.get("bug_id"):
                    batch_map[str(item["bug_id"]).strip()] = item
        except Exception as exc:
            warnings.append(f"Batch assessment chunk fell back to single-bug mode ({exc}).")

        for bug in chunk:
            bug_id = str(bug["bug_id"]).strip()
            item = batch_map.get(bug_id)
            if item is not None:
                ai_sev = str(item.get("ai_severity", "")).strip().title()
                if ai_sev not in SEVERITY_RANK:
                    ai_sev = str(bug.get("reporter_severity", "Medium")).strip().title()
                justification = str(item.get("justification", "")).strip()
                summary = str(item.get("developer_summary", "")).strip()
                if ai_sev in SEVERITY_RANK and justification and summary:
                    results_by_id[bug_id] = {
                        "ai_severity": ai_sev,
                        "severity_justification": justification,
                        "developer_summary": summary,
                    }
                    continue

            try:
                results_by_id[bug_id] = assess_bug(client, bug, model_name=model_name)
            except Exception as exc:
                warnings.append(f"Bug {bug_id} assessment fallback used ({exc}).")
                fallback_sev = str(bug.get("reporter_severity", "Medium")).strip().title()
                if fallback_sev not in SEVERITY_RANK:
                    fallback_sev = "Medium"
                results_by_id[bug_id] = {
                    "ai_severity": fallback_sev,
                    "severity_justification": f"Fallback to reporter severity after AI error: {exc}",
                    "developer_summary": fallback_summary(bug),
                }

        processed = min(chunk_start + len(chunk), total)
        if progress_callback is not None:
            progress_callback(processed, total)

    return results_by_id, warnings


def union_duplicates(df: pd.DataFrame, duplicate_pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = {index: index for index in df.index}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, right in duplicate_pairs:
        if left in df.index and right in df.index and same_module(df.loc[left, "module"], df.loc[right, "module"]):
            union(left, right)

    groups: dict[int, list[int]] = {}
    for index in df.index:
        groups.setdefault(find(index), []).append(index)
    return [sorted(group) for group in groups.values() if len(group) > 1]


def representative_index(group: list[int], df: pd.DataFrame) -> int:
    return min(
        group,
        key=lambda index: (
            str(df.loc[index, "reported_on"]).strip(),
            0 if str(df.loc[index, "steps"]).strip() else 1,
            index,
        ),
    )


def severity_shift_label(reporter_sev: str, ai_sev: str) -> str:
    rep_rank = SEVERITY_RANK.get(reporter_sev, 0)
    ai_rank = SEVERITY_RANK.get(ai_sev, 0)
    if ai_rank > rep_rank:
        return "Upgraded"
    if ai_rank < rep_rank:
        return "Downgraded"
    return "Matched"


def build_unique_dataframe(
    df: pd.DataFrame,
    duplicate_groups: list[list[int]],
    assessments_by_id: dict[str, dict[str, str]],
) -> pd.DataFrame:
    group_by_member: dict[int, list[int]] = {}
    for group in duplicate_groups:
        for index in group:
            group_by_member[index] = group

    duplicate_ids = set(group_by_member)
    unique_indices = [index for index in df.index if index not in duplicate_ids]
    for group in duplicate_groups:
        unique_indices.append(representative_index(group, df))
    unique_indices = sorted(set(unique_indices))

    rows: list[dict[str, Any]] = []
    for index in unique_indices:
        bug = df.loc[index].to_dict()
        bug_id = str(bug["bug_id"])
        assessment = assessments_by_id.get(
            bug_id,
            {
                "ai_severity": bug["reporter_severity"],
                "severity_justification": "Not assessed.",
                "developer_summary": fallback_summary(bug),
            },
        )
        group = group_by_member.get(index, [index])
        merged_ids = [str(df.loc[member_idx, "bug_id"]) for member_idx in group if member_idx != index]

        row = {column: bug[column] for column in REQUIRED_COLUMNS}
        row["ai_severity"] = assessment["ai_severity"]
        row["AI severity"] = assessment["ai_severity"]
        row["Severity Shift"] = severity_shift_label(bug["reporter_severity"], assessment["ai_severity"])
        row["severity_justification"] = assessment["severity_justification"]
        row["developer_summary"] = assessment["developer_summary"]
        row["Duplicate Count"] = len(group)
        row["Merged Bug IDs"] = ", ".join(merged_ids) if merged_ids else "—"
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=REQUIRED_COLUMNS + [
            "AI severity", "Severity Shift", "severity_justification",
            "developer_summary", "Duplicate Count", "Merged Bug IDs",
        ])

    unique_df = pd.DataFrame(rows)
    unique_df["_rank"] = unique_df["AI severity"].map(SEVERITY_RANK).fillna(0)
    unique_df = (
        unique_df.sort_values(["_rank", "Duplicate Count", "reported_on"], ascending=[False, False, True])
        .drop(columns="_rank")
        .reset_index(drop=True)
    )
    return unique_df


def compute_dataset_summary(df: pd.DataFrame, cross_module_blocked: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total_reports": int(len(df)),
        "module_count": int(df["module"].nunique()),
        "missing_steps": int(df["steps"].eq("").sum()),
        "critical_reporter": int(df["reporter_severity"].eq("Critical").sum()),
        "high_reporter": int(df["reporter_severity"].eq("High").sum()),
        "cross_module_blocked": int(len(cross_module_blocked)),
    }


def compute_analysis_metrics(
    raw_df: pd.DataFrame,
    unique_df: pd.DataFrame,
    duplicate_groups: list[list[int]],
    duplicate_decisions: list[dict[str, Any]],
    cross_module_blocked: list[dict[str, Any]],
) -> dict[str, Any]:
    total_reports = int(len(raw_df))
    unique_count = int(len(unique_df))
    duplicates_merged = max(total_reports - unique_count, 0)
    dedup_pct = round((duplicates_merged / total_reports) * 100, 1) if total_reports else 0.0
    confirmed_pairs = sum(1 for d in duplicate_decisions if d.get("AI duplicate") == "Yes")

    return {
        "total_reports": total_reports,
        "unique_bugs": unique_count,
        "duplicates_merged": duplicates_merged,
        "dedup_pct": dedup_pct,
        "duplicate_groups": len(duplicate_groups),
        "candidate_pairs": len(duplicate_decisions),
        "confirmed_pairs": confirmed_pairs,
        "cross_module_blocked": len(cross_module_blocked),
        "ai_critical": int(unique_df["AI severity"].eq("Critical").sum()) if not unique_df.empty else 0,
        "ai_high": int(unique_df["AI severity"].eq("High").sum()) if not unique_df.empty else 0,
        "upgraded_count": int(unique_df["Severity Shift"].eq("Upgraded").sum()) if not unique_df.empty else 0,
        "downgraded_count": int(unique_df["Severity Shift"].eq("Downgraded").sum()) if not unique_df.empty else 0,
        "matched_count": int(unique_df["Severity Shift"].eq("Matched").sum()) if not unique_df.empty else 0,
    }


def compute_module_breakdown(raw_df: pd.DataFrame, unique_df: pd.DataFrame) -> pd.DataFrame:
    raw_counts = raw_df.groupby("module").size().rename("Total Reports")
    unique_counts = unique_df.groupby("module").size().rename("Unique Bugs")
    crit_high = (
        unique_df[unique_df["AI severity"].isin(["Critical", "High"])]
        .groupby("module")
        .size()
        .rename("Critical/High AI")
    )
    summary = pd.concat([raw_counts, unique_counts, crit_high], axis=1).fillna(0).astype(int)
    summary["Duplicates Merged"] = (summary["Total Reports"] - summary["Unique Bugs"]).clip(lower=0)
    return summary.reset_index().rename(columns={"module": "Module"}).sort_values("Total Reports", ascending=False)


def compute_severity_comparison(unique_df: pd.DataFrame) -> pd.DataFrame:
    if unique_df.empty:
        return pd.DataFrame({"Severity": SEVERITY_ORDER, "Reporter": [0] * 4, "AI": [0] * 4})
    rep_counts = unique_df["reporter_severity"].value_counts()
    ai_counts = unique_df["AI severity"].value_counts()
    return pd.DataFrame({
        "Severity": SEVERITY_ORDER,
        "Reporter": [int(rep_counts.get(sev, 0)) for sev in SEVERITY_ORDER],
        "AI": [int(ai_counts.get(sev, 0)) for sev in SEVERITY_ORDER],
    })


def filter_unique_bugs(
    unique_df: pd.DataFrame,
    modules: list[str],
    ai_severities: list[str],
    reporter_severities: list[str],
    only_duplicates: bool,
    search_query: str,
) -> pd.DataFrame:
    filtered = unique_df.copy()
    if modules:
        filtered = filtered[filtered["module"].isin(modules)]
    if ai_severities:
        filtered = filtered[filtered["AI severity"].isin(ai_severities)]
    if reporter_severities:
        filtered = filtered[filtered["reporter_severity"].isin(reporter_severities)]
    if only_duplicates:
        filtered = filtered[filtered["Duplicate Count"] > 1]
    query = search_query.strip().lower()
    if query:
        mask = (
            filtered["bug_id"].str.lower().str.contains(query, na=False)
            | filtered["title"].str.lower().str.contains(query, na=False)
            | filtered["developer_summary"].str.lower().str.contains(query, na=False)
        )
        filtered = filtered[mask]
    return filtered.reset_index(drop=True)


def run_analysis_pipeline(
    df: pd.DataFrame,
    api_key: str,
    threshold: float,
    model_name: str,
    use_batch_mode: bool,
    dup_progress_cb: Any = None,
    assess_progress_cb: Any = None,
) -> dict[str, Any]:
    client = groq_client(api_key)
    candidate_pairs = find_candidate_pairs(df, threshold)
    cross_module_blocked = find_cross_module_similar_pairs(df, threshold)
    all_warnings: list[str] = []

    if use_batch_mode:
        duplicate_pairs, duplicate_decisions, dup_warnings = confirm_duplicates_batch(
            client,
            df,
            candidate_pairs,
            model_name=model_name,
            progress_callback=dup_progress_cb,
        )
        all_warnings.extend(dup_warnings)
    else:
        duplicate_pairs = []
        duplicate_decisions = []
        total_candidates = len(candidate_pairs)
        for pos, (left, right, score) in enumerate(candidate_pairs, start=1):
            left_row = df.loc[left].to_dict()
            right_row = df.loc[right].to_dict()
            try:
                decision = confirm_duplicate(client, left_row, right_row, model_name=model_name)
            except Exception as exc:
                all_warnings.append(f"Pair {left_row['bug_id']} vs {right_row['bug_id']} error: {exc}")
                decision = {"duplicate": False, "reason": f"AI error during duplicate check: {exc}"}
            if decision["duplicate"] and same_module(left_row["module"], right_row["module"]):
                duplicate_pairs.append((left, right))
            duplicate_decisions.append({
                "Module": left_row["module"],
                "Bug A": left_row["bug_id"],
                "Title A": left_row["title"],
                "Bug B": right_row["bug_id"],
                "Title B": right_row["title"],
                "Similarity": round(score, 3),
                "AI duplicate": "Yes" if decision["duplicate"] else "No",
                "Reason": decision["reason"],
            })
            if dup_progress_cb is not None:
                dup_progress_cb(pos, total_candidates)

    duplicate_groups = union_duplicates(df, duplicate_pairs)
    duplicate_member_ids = {index for group in duplicate_groups for index in group}
    unique_indices = [index for index in df.index if index not in duplicate_member_ids]
    for group in duplicate_groups:
        unique_indices.append(representative_index(group, df))
    unique_indices = sorted(set(unique_indices))
    unique_bugs = [df.loc[index].to_dict() for index in unique_indices]

    if use_batch_mode:
        assessments_by_id, assess_warnings = assess_bugs_batch(
            client,
            unique_bugs,
            model_name=model_name,
            progress_callback=assess_progress_cb,
        )
        all_warnings.extend(assess_warnings)
    else:
        assessments_by_id = {}
        total_unique = len(unique_bugs)
        for pos, bug in enumerate(unique_bugs, start=1):
            bug_id = str(bug["bug_id"])
            try:
                assessments_by_id[bug_id] = assess_bug(client, bug, model_name=model_name)
            except Exception as exc:
                all_warnings.append(f"Bug {bug_id} assessment fallback used ({exc}).")
                assessments_by_id[bug_id] = {
                    "ai_severity": bug["reporter_severity"],
                    "severity_justification": f"Fallback to reporter severity after AI error: {exc}",
                    "developer_summary": fallback_summary(bug),
                }
            if assess_progress_cb is not None:
                assess_progress_cb(pos, total_unique)

    unique_df = build_unique_dataframe(df, duplicate_groups, assessments_by_id)
    metrics = compute_analysis_metrics(df, unique_df, duplicate_groups, duplicate_decisions, cross_module_blocked)

    return {
        "raw_df": df,
        "unique_df": unique_df,
        "duplicate_groups": duplicate_groups,
        "duplicate_decisions": duplicate_decisions,
        "cross_module_blocked": cross_module_blocked,
        "metrics": metrics,
        "warnings": all_warnings,
        "model_name": model_name,
        "threshold": threshold,
    }


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .hero-banner {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            border: 1px solid rgba(99, 102, 241, 0.28);
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.12), rgba(139, 92, 246, 0.10));
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            opacity: 0.88;
            margin: 0;
        }
        .rule-pill {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(16, 185, 129, 0.4);
            background: rgba(16, 185, 129, 0.12);
            margin-top: 0.55rem;
        }
        .sev-badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .sev-critical { background: rgba(239, 68, 68, 0.18); border: 1px solid rgba(239, 68, 68, 0.45); color: #ef4444; }
        .sev-high { background: rgba(249, 115, 22, 0.18); border: 1px solid rgba(249, 115, 22, 0.45); color: #f97316; }
        .sev-medium { background: rgba(234, 179, 8, 0.18); border: 1px solid rgba(234, 179, 8, 0.45); color: #eab308; }
        .sev-low { background: rgba(59, 130, 246, 0.18); border: 1px solid rgba(59, 130, 246, 0.45); color: #3b82f6; }
        .bug-card {
            padding: 1rem 1.15rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.06);
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity: str) -> str:
    cls = {
        "Critical": "sev-critical",
        "High": "sev-high",
        "Medium": "sev-medium",
        "Low": "sev-low",
    }.get(severity, "sev-medium")
    return f'<span class="sev-badge {cls}">{severity}</span>'


def style_severity_cell(val: str) -> str:
    colors = {
        "Critical": "background-color: rgba(239, 68, 68, 0.16); color: #dc2626; font-weight: 600;",
        "High": "background-color: rgba(249, 115, 22, 0.16); color: #ea580c; font-weight: 600;",
        "Medium": "background-color: rgba(234, 179, 8, 0.16); color: #ca8a04; font-weight: 600;",
        "Low": "background-color: rgba(59, 130, 246, 0.16); color: #2563eb; font-weight: 600;",
    }
    return colors.get(str(val), "")


def render_results_workspace(result: dict[str, Any]) -> None:
    raw_df = result["raw_df"]
    unique_df = result["unique_df"]
    duplicate_groups = result["duplicate_groups"]
    duplicate_decisions = result["duplicate_decisions"]
    cross_module_blocked = result["cross_module_blocked"]
    metrics = result["metrics"]
    warnings = result["warnings"]

    if warnings:
        with st.expander(f"Pipeline notices ({len(warnings)})", expanded=False):
            for note in warnings:
                st.warning(note)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Uploaded Reports", metrics["total_reports"])
    m2.metric("Unique Bugs", metrics["unique_bugs"])
    m3.metric("Duplicates Merged", metrics["duplicates_merged"], delta=f"-{metrics['dedup_pct']}%")
    m4.metric("Duplicate Groups", metrics["duplicate_groups"])
    m5.metric("AI Critical / High", f"{metrics['ai_critical']} / {metrics['ai_high']}")
    m6.metric("Cross-Module Blocked", metrics["cross_module_blocked"])

    tab_prioritized, tab_groups, tab_analytics, tab_audit = st.tabs([
        "Prioritized Unique Bugs",
        "Duplicate Groups & Module Rule",
        "Analytics & Severity Shift",
        "AI Decisions Audit",
    ])

    with tab_prioritized:
        st.subheader("Prioritized unique bug queue")
        st.caption(
            "Ranked from Critical to Low by independent AI severity. "
            "Original reporter severity is preserved side by side."
        )

        f1, f2, f3, f4, f5 = st.columns([1.4, 1.3, 1.3, 1.1, 1.8])
        all_modules = sorted(unique_df["module"].unique().tolist()) if not unique_df.empty else []
        selected_modules = f1.multiselect("Module", all_modules, default=[])
        selected_ai_sev = f2.multiselect("AI Severity", SEVERITY_ORDER, default=[])
        selected_rep_sev = f3.multiselect("Reporter Severity", SEVERITY_ORDER, default=[])
        only_dups = f4.checkbox("Merged groups only", value=False)
        search_text = f5.text_input("Search ID / title / summary", placeholder="e.g. payment, OAuth, BUG-0005")

        filtered_df = filter_unique_bugs(
            unique_df,
            selected_modules,
            selected_ai_sev,
            selected_rep_sev,
            only_dups,
            search_text,
        )
        st.caption(f"Showing {len(filtered_df)} of {len(unique_df)} unique bugs (filtered via Pandas).")

        display_columns = [
            "bug_id",
            "module",
            "reported_on",
            "title",
            "reporter_severity",
            "AI severity",
            "Severity Shift",
            "Duplicate Count",
            "Merged Bug IDs",
            "severity_justification",
            "developer_summary",
            "steps",
        ]
        if not filtered_df.empty:
            styled = filtered_df[display_columns].style.map(
                style_severity_cell,
                subset=["reporter_severity", "AI severity"],
            )
            st.dataframe(styled, width="stretch", hide_index=True)
        else:
            st.info("No bugs match the current filters.")

        dl1, dl2, _ = st.columns([1.2, 1.2, 2.6])
        export_columns = [
            "bug_id",
            "module",
            "reported_on",
            "title",
            "steps",
            "reporter_severity",
            "AI severity",
            "Severity Shift",
            "severity_justification",
            "developer_summary",
            "Duplicate Count",
            "Merged Bug IDs",
        ]
        csv_output = filtered_df[export_columns].to_csv(index=False).encode("utf-8")
        dl1.download_button(
            "Download cleaned bug list (CSV)",
            data=csv_output,
            file_name="cleaned_prioritized_bugs.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
        if duplicate_decisions:
            decisions_csv = pd.DataFrame(duplicate_decisions).to_csv(index=False).encode("utf-8")
            dl2.download_button(
                "Download duplicate audit (CSV)",
                data=decisions_csv,
                file_name="duplicate_decisions.csv",
                mime="text/csv",
                width="stretch",
            )

        if not filtered_df.empty:
            st.divider()
            st.subheader("Developer bug brief inspector")
            bug_options = [
                f"{row['bug_id']} | [{row['AI severity']}] {row['module']} — {row['title']}"
                for _, row in filtered_df.iterrows()
            ]
            if st.session_state.get("inspector_bug_label") not in bug_options:
                st.session_state["inspector_bug_label"] = bug_options[0]
            selected_label = st.selectbox(
                "Select a prioritized bug to inspect full developer brief",
                bug_options,
                key="inspector_bug_label",
            )
            selected_bug_id = selected_label.split(" | ", 1)[0]
            bug = filtered_df[filtered_df["bug_id"] == selected_bug_id].iloc[0]
            rep_badge = severity_badge_html(bug["reporter_severity"])
            ai_badge = severity_badge_html(bug["AI severity"])
            steps_display = bug["steps"] if str(bug["steps"]).strip() else "No reproduction steps provided by reporter."
            st.markdown(
                f"""
                <div class="bug-card">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; align-items:center;">
                        <div><strong>{bug['bug_id']}</strong> · <span>{bug['module']}</span> · <span>Reported {bug['reported_on']}</span></div>
                        <div>Reporter: {rep_badge} &nbsp;|&nbsp; AI: {ai_badge} &nbsp;|&nbsp; Reports merged: <strong>{bug['Duplicate Count']}</strong></div>
                    </div>
                    <h4 style="margin:0.55rem 0 0.45rem 0;">{bug['title']}</h4>
                    <p style="margin:0.25rem 0;"><strong>Merged IDs:</strong> {bug['Merged Bug IDs']}</p>
                    <p style="margin:0.25rem 0;"><strong>Steps to Reproduce:</strong> {steps_display}</p>
                    <p style="margin:0.25rem 0;"><strong>AI Severity Justification:</strong> {bug['severity_justification']}</p>
                    <p style="margin:0.45rem 0 0 0;"><strong>Developer-Ready Summary:</strong><br/>{bug['developer_summary']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_groups:
        st.subheader("Confirmed duplicate groups")
        decision_lookup = {
            (d["Bug A"], d["Bug B"]): d["Reason"]
            for d in duplicate_decisions
            if d.get("AI duplicate") == "Yes"
        }
        if duplicate_groups:
            for number, group in enumerate(duplicate_groups, start=1):
                rep_idx = representative_index(group, raw_df)
                rep_row = raw_df.loc[rep_idx]
                group_df = raw_df.loc[group].copy()
                group_df["Role"] = ["Representative" if idx == rep_idx else "Merged Duplicate" for idx in group]
                header = (
                    f"Group {number} · {rep_row['module']} · {len(group)} reports "
                    f"(Kept {rep_row['bug_id']}: {rep_row['title']})"
                )
                with st.expander(header, expanded=number <= 2):
                    st.dataframe(
                        group_df[["Role", "bug_id", "module", "reported_on", "title", "steps", "reporter_severity"]],
                        width="stretch",
                        hide_index=True,
                    )
                    group_ids = set(group_df["bug_id"].tolist())
                    reasons = [
                        f"- **{a} vs {b}**: {reason}"
                        for (a, b), reason in decision_lookup.items()
                        if a in group_ids and b in group_ids
                    ]
                    if reasons:
                        st.markdown("**AI Duplicate Reasoning:**\n" + "\n".join(reasons))
        else:
            st.success("No confirmed duplicate groups found at this threshold.")

        st.divider()
        st.subheader("Python cross-module safeguard audit")
        st.caption(
            "Critical AI Rule: Bugs from different modules can never be marked as duplicates. "
            "Python blocks cross-module pairs before and after the Groq step."
        )
        if cross_module_blocked:
            st.dataframe(pd.DataFrame(cross_module_blocked), width="stretch", hide_index=True)
        else:
            st.info("No cross-module title pairs exceeded the similarity threshold.")

    with tab_analytics:
        st.subheader("Pandas-computed deduplication & severity analytics")
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("**Reporter vs AI Severity (Unique Bugs)**")
            sev_df = compute_severity_comparison(unique_df)
            st.bar_chart(sev_df.set_index("Severity"))
            st.dataframe(sev_df, width="stretch", hide_index=True)

        with c_right:
            st.markdown("**Module Breakdown (Total vs Unique Bugs)**")
            mod_df = compute_module_breakdown(raw_df, unique_df)
            st.bar_chart(mod_df.set_index("Module")[["Total Reports", "Unique Bugs"]])
            st.dataframe(mod_df, width="stretch", hide_index=True)

        s1, s2, s3 = st.columns(3)
        s1.metric("Severity Matched", metrics["matched_count"])
        s2.metric("Severity Upgraded by AI", metrics["upgraded_count"])
        s3.metric("Severity Downgraded by AI", metrics["downgraded_count"])

    with tab_audit:
        st.subheader("Candidate pair AI decisions")
        st.caption("Use this audit log to manually verify AI duplicate decisions and reasons.")
        if duplicate_decisions:
            dec_df = pd.DataFrame(duplicate_decisions)
            audit_filter = st.radio(
                "Filter candidate decisions",
                ["All pairs", "Confirmed duplicates (Yes)", "Rejected candidates (No)"],
                horizontal=True,
            )
            if audit_filter == "Confirmed duplicates (Yes)":
                dec_df = dec_df[dec_df["AI duplicate"] == "Yes"]
            elif audit_filter == "Rejected candidates (No)":
                dec_df = dec_df[dec_df["AI duplicate"] == "No"]
            st.dataframe(dec_df, width="stretch", hide_index=True)
        else:
            st.info("No same-module candidate title pairs met the similarity threshold.")


def main() -> None:
    st.set_page_config(
        page_title="Bug Report Deduplicator & Prioritizer",
        page_icon="🐞",
        layout="wide",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🐞 Bug Report Deduplicator & Prioritizer</div>
            <p class="hero-subtitle">
                Screen QA CSV exports with Python &amp; Pandas, confirm true duplicates via Groq AI,
                enforce strict module isolation, and export a developer-ready prioritized backlog.
            </p>
            <span class="rule-pill">Critical AI Rule Active: Cross-module duplicates blocked in Python before &amp; after AI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key = get_groq_key()

    with st.sidebar:
        st.header("Configuration")

        data_source = st.radio(
            "Dataset source",
            ["Upload CSV", "Use Sample Dataset"],
            index=0,
            help="Upload your own QA export or load data/bug_reports.csv directly.",
        )

        model_name = st.selectbox(
            "Groq Model",
            AVAILABLE_MODELS,
            index=0,
            help="All models use JSON Object Mode where required.",
        )
        threshold = st.slider(
            "Title similarity threshold (difflib)",
            min_value=0.50,
            max_value=0.95,
            value=0.72,
            step=0.01,
            help="Lower threshold finds more candidate pairs; higher threshold is stricter.",
        )
        use_batch_mode = st.toggle(
            "Batched AI processing (Recommended)",
            value=True,
            help="Sends small chunks of 6–8 rows with minimal fields to stay within Groq rate limits.",
        )

        st.divider()
        if api_key:
            st.success("GROQ_API_KEY detected (.env / Secrets)")
        else:
            st.error("GROQ_API_KEY missing. Add it to .env or Streamlit Secrets.")

        st.info(
            "**Responsible AI Safeguards**\n"
            "- Reporter severity is never overwritten\n"
            "- Counts & filters run strictly in Pandas\n"
            "- Only minimal bug fields sent to Groq\n"
            "- Cross-module duplicates blocked in Python"
        )

    raw_df: pd.DataFrame | None = None
    source_name = ""

    if data_source == "Use Sample Dataset":
        if not SAMPLE_CSV_PATH.exists():
            st.error(f"Sample CSV not found at {SAMPLE_CSV_PATH}.")
            st.stop()
        try:
            raw_df = pd.read_csv(SAMPLE_CSV_PATH)
            source_name = "sample:data/bug_reports.csv"
        except Exception as exc:
            st.error(f"Could not read sample CSV: {exc}")
            st.stop()
    else:
        uploaded = st.file_uploader(
            "Upload bug report CSV (`bug_id, module, reported_on, title, steps, reporter_severity`)",
            type=["csv"],
        )
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
                source_name = f"upload:{uploaded.name}:{uploaded.size}"
            except Exception as exc:
                st.error(f"Could not read the uploaded CSV: {exc}")
                st.stop()

    if raw_df is None:
        st.info(
            "Upload a CSV file above, or switch **Dataset source** in the sidebar to **Use Sample Dataset** "
            "to try the 112-row sample QA export right away."
        )
        return

    valid, message = validate_bug_csv(raw_df)
    if not valid:
        st.error(message)
        return

    df = clean_bug_df(raw_df)

    # Clear cached results if a different CSV was loaded
    if st.session_state.get("dataset_source_id") != source_name:
        st.session_state["dataset_source_id"] = source_name
        st.session_state.pop("analysis_result", None)

    preview_candidates = find_candidate_pairs(df, threshold)
    preview_cross_blocked = find_cross_module_similar_pairs(df, threshold)
    ds_summary = compute_dataset_summary(df, preview_cross_blocked)

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Rows Loaded", ds_summary["total_reports"])
    p2.metric("Modules", ds_summary["module_count"])
    p3.metric("Same-Module Candidates", len(preview_candidates))
    p4.metric("Cross-Module Protected", ds_summary["cross_module_blocked"])
    p5.metric("Bugs Missing Steps", ds_summary["missing_steps"])

    with st.expander("Preview uploaded CSV data", expanded="analysis_result" not in st.session_state):
        preview_module = st.multiselect(
            "Filter preview by module",
            sorted(df["module"].unique().tolist()),
            default=[],
            key="preview_module_filter",
        )
        preview_df = df[df["module"].isin(preview_module)] if preview_module else df
        st.dataframe(preview_df, width="stretch", hide_index=True)

    if len(preview_candidates) > 60:
        st.warning(
            f"{len(preview_candidates)} same-module candidate pairs found at threshold {threshold:.2f}. "
            "Consider raising the similarity threshold to reduce AI API usage."
        )

    run_col, clear_col = st.columns([2, 1])
    analyse_clicked = run_col.button(
        "Analyse & Prioritize Bugs",
        type="primary",
        disabled=not api_key,
        width="stretch",
    )
    if clear_col.button(
        "Reset Analysis",
        disabled="analysis_result" not in st.session_state,
        width="stretch",
    ):
        st.session_state.pop("analysis_result", None)
        st.rerun()

    if analyse_clicked:
        dup_progress = st.progress(0, text="Screening same-module candidate pairs with Groq...")
        assess_progress = st.progress(0, text="Waiting to assess unique bugs...")

        def on_dup_progress(done: int, total: int) -> None:
            ratio = done / max(total, 1)
            dup_progress.progress(ratio, text=f"Duplicate screening: {done}/{total} candidate pairs")

        def on_assess_progress(done: int, total: int) -> None:
            ratio = done / max(total, 1)
            assess_progress.progress(ratio, text=f"Assessing unique bugs: {done}/{total}")

        try:
            with st.spinner("Running deduplication and severity prioritization..."):
                result = run_analysis_pipeline(
                    df=df,
                    api_key=api_key,
                    threshold=threshold,
                    model_name=model_name,
                    use_batch_mode=use_batch_mode,
                    dup_progress_cb=on_dup_progress,
                    assess_progress_cb=on_assess_progress,
                )
            dup_progress.progress(1.0, text=f"Duplicate screening complete ({len(preview_candidates)} pairs)")
            assess_progress.progress(1.0, text=f"Unique bug assessment complete ({result['metrics']['unique_bugs']} bugs)")
            st.session_state["analysis_result"] = result
        except json.JSONDecodeError as exc:
            st.error(f"Groq returned invalid JSON. Please retry: {exc}")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    if "analysis_result" in st.session_state:
        st.divider()
        render_results_workspace(st.session_state["analysis_result"])


if __name__ == "__main__":
    main()
