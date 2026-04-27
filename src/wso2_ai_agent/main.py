from __future__ import annotations

import argparse
import re
from pathlib import Path

from dotenv import load_dotenv

from .graph import run_workflow
from .log_parser_tool import extract_all_error_lines, extract_error_context, extract_error_contexts, get_low_confidence_lookback


def _escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>")


def _stringify(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "N/A"
    return str(value)


def _render_kv_table(title: str, rows: list[tuple[str, object]]) -> str:
    lines = [f"## {title}", "| Field | Value |", "|---|---|"]
    added = 0
    for field, value in rows:
        if value is None:
            continue
        text = _stringify(value)
        if text == "":
            continue
        lines.append(f"| {_escape_cell(field)} | {_escape_cell(text)} |")
        added += 1

    if added == 0:
        lines.append("| Status | N/A |")

    return "\n".join(lines)


def _render_list_table(title: str, items: list[str], value_column: str) -> str:
    lines = [f"## {title}", f"| # | {value_column} |", "|---:|---|"]
    if not items:
        lines.append("| 1 | N/A |")
        return "\n".join(lines)

    for index, item in enumerate(items, start=1):
        lines.append(f"| {index} | {_escape_cell(_stringify(item))} |")

    return "\n".join(lines)


def _render_text_section(title: str, content: str) -> str:
    text = content.strip() if content else "N/A"
    return f"## {title}\n{text}"


def _render_bullet_section(title: str, items: list[str]) -> str:
    if not items:
        return f"## {title}\n- N/A"

    lines = [f"## {title}"]
    lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)


def _extract_error_explanation(error_log: str, findings: list[str], summary: str | None) -> str:
    for line in error_log.splitlines():
        stripped = line.strip()
        if stripped.startswith("Caused by:"):
            return stripped

    for line in error_log.splitlines():
        stripped = line.strip()
        if "Exception" in stripped or "ERROR" in stripped:
            return stripped

    if findings:
        return findings[0]
    return summary or "N/A"


def _build_fallback_findings(error_explanation: str, errors: list[str]) -> list[str]:
    findings = [
        f"Primary observed failure: {error_explanation}",
        "Automated source-resolution or LLM generation did not complete fully for this run.",
        "Current output is based on deterministic fallback synthesis.",
    ]
    if errors:
        findings.append(f"Pipeline note: {errors[0]}")
    return findings


def _build_fallback_remediations(errors: list[str]) -> list[str]:
    steps = [
        "Verify repository/source mapping coverage and rerun the analysis with the same log sample.",
        "Verify network/API access and credentials for GitHub and model provider before rerunning.",
        "Review the primary stack-trace component and validate SQL/database/config dependencies in that path.",
    ]
    if errors:
        steps.append("Review the latest pipeline note and retry after addressing repository access or runtime dependencies.")
    return steps


def _sanitize_user_text(value: str) -> str:
    text = value or ""
    patterns = [
        r"(?i)\bllm-timeout\b",
        r"(?i)\binvocation failed\b",
        r"(?i)\bllm invocation timed out after\s*\d+s\b",
        r"(?i)\bllm invocation failed after retries\b:?",
    ]

    for pattern in patterns:
        text = re.sub(pattern, "", text)

    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_internal_remediation_step(step: str) -> bool:
    lowered = step.lower()
    blocked_tokens = [
        "--llm-timeout-seconds",
        "--llm-retry-count",
        "ai agent",
        "model setting",
        "prompt",
        "internal configuration",
        "agent parameter",
    ]
    return any(token in lowered for token in blocked_tokens)


def _sanitize_remediation_steps(steps: list[str]) -> list[str]:
    cleaned: list[str] = []
    for step in steps:
        if _is_internal_remediation_step(step):
            continue
        sanitized = _sanitize_user_text(step)
        if sanitized:
            cleaned.append(sanitized)
    return cleaned


def _extract_primary_timestamp(summary_segment: str) -> str | None:
    for line in summary_segment.splitlines():
        lowered = line.lower()
        if "error" in lowered or "fatal" in lowered or "exception" in lowered or "caused by" in lowered:
            match = re.search(r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{3,6})?)", line)
            if match:
                return match.group(1).replace("T", " ")

    match = re.search(r"primary error at\s+([^)]+)\)", summary_segment)
    if not match:
        return None
    value = match.group(1).strip()
    return value if value and value.lower() != "unknown" else None


def _truncate_text(text: str, max_kb: int) -> str:
    limit = max(1, max_kb) * 1024
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", errors="ignore") + "\n[...truncated...]"


def _build_secondary_error_context(all_detected_errors: list[str], max_items: int = 20) -> str:
    if not all_detected_errors:
        return ""

    selected = all_detected_errors[: max(1, max_items)]
    lines = ["Secondary errors observed in the same log:"]
    lines.extend(f"- {item}" for item in selected)
    if len(all_detected_errors) > len(selected):
        lines.append(f"- ...and {len(all_detected_errors) - len(selected)} more secondary errors")
    return "\n".join(lines)


def _render_detected_errors_section(all_detected_errors: list[str]) -> str:
    if not all_detected_errors:
        return _render_bullet_section("All Detected Errors", ["N/A"])
    return _render_bullet_section("All Detected Errors", all_detected_errors)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    default_error_log = root / "examples" / "sample_error.log"
    default_package_map = root / "config" / "package_repo_map.json"
    default_repo_catalog = root / "config" / "wso2_repo_catalog.json"

    parser = argparse.ArgumentParser(
        description="WSO2 AI Agent for stack-trace-based RCA against GitHub source"
    )
    parser.add_argument(
        "--error-log-file",
        default=None,
        help="Path to a text file containing the error log / stack trace",
    )
    parser.add_argument(
        "--target-ref",
        default="v9.28.0",
        help="Git tag/branch/commit to inspect (for example: v9.28.0)",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model name",
    )
    parser.add_argument(
        "--fallback-ref",
        action="append",
        default=["master", "main"],
        help="Additional git refs to try if source lookup fails (repeatable)",
    )
    parser.add_argument(
        "--package-map-file",
        default=str(default_package_map),
        help="Optional JSON mapping file for package-prefix -> GitHub repo slug",
    )
    parser.add_argument(
        "--repo-catalog-file",
        default=str(default_repo_catalog),
        help="Optional JSON list of WSO2 repository slugs for heuristic org-wide mapping",
    )
    parser.add_argument(
        "--disable-llm-focus",
        action="store_true",
        help="Disable LLM-based focus-line inference and use heuristic focus-line selection only",
    )
    parser.add_argument(
        "--llm-timeout-seconds",
        type=int,
        default=60,
        help="Timeout in seconds per LLM invocation",
    )
    parser.add_argument(
        "--llm-retry-count",
        type=int,
        default=1,
        help="Retry count for each LLM invocation after failure/timeout",
    )
    parser.add_argument(
        "--rca-timeout-seconds",
        type=int,
        default=None,
        help="Optional dedicated timeout in seconds for the final RCA LLM step (defaults to --llm-timeout-seconds)",
    )
    parser.add_argument(
        "--max-resolution-attempts",
        type=int,
        default=24,
        help="Maximum source-resolution attempts across frame/repo candidates",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show progress logs for parse/map/fetch/rca stages",
    )
    parser.add_argument(
        "--log-window-size-kb",
        type=int,
        default=50,
        help="Initial summary segment size in KB from streaming log parser",
    )
    parser.add_argument(
        "--low-confidence-threshold",
        type=float,
        default=0.6,
        help="If RCA confidence is below this value, fetch 5-minute prior logs and re-run once",
    )
    parser.add_argument(
        "--disable-log-preprocessing",
        action="store_true",
        help="Disable streaming log preprocessing and use raw full log input",
    )
    parser.add_argument(
        "--multi-error-mode",
        action="store_true",
        help="Extract and analyze multiple error incidents from the log (default: single primary incident)",
    )
    parser.add_argument(
        "--max-incidents",
        type=int,
        default=3,
        help="Maximum number of incidents to extract in multi-error mode (default: 3)",
    )
    return parser.parse_args()


def resolve_error_log_path(args: argparse.Namespace) -> Path:
    root = Path(__file__).resolve().parents[2]
    default_error_log = root / "examples" / "sample_error.log"

    if args.error_log_file:
        return Path(args.error_log_file).expanduser()

    user_input = input(
        f"Enter error log path (press Enter for default: {default_error_log}): "
    ).strip()
    if not user_input:
        return default_error_log

    return Path(user_input).expanduser()


def main() -> None:
    load_dotenv()
    args = parse_args()
    error_log_path = resolve_error_log_path(args)

    # Read full log for later use
    with open(error_log_path, "r", encoding="utf-8") as file:
        full_error_log = file.read()

    all_detected_errors = extract_all_error_lines(
        log_file=str(error_log_path),
        max_items=1000,
    )
    secondary_error_context = _build_secondary_error_context(all_detected_errors=all_detected_errors, max_items=25)

    workflow_kwargs = {
        "target_ref": args.target_ref,
        "package_map_path": args.package_map_file,
        "repo_catalog_path": args.repo_catalog_file,
        "model_name": args.model,
        "fallback_refs": args.fallback_ref,
        "enable_llm_focus": not args.disable_llm_focus,
        "llm_timeout_seconds": max(1, args.llm_timeout_seconds),
        "llm_retry_count": max(0, args.llm_retry_count),
        "rca_timeout_seconds": max(1, args.rca_timeout_seconds) if args.rca_timeout_seconds is not None else None,
        "max_resolution_attempts": max(1, args.max_resolution_attempts),
        "progress_enabled": args.progress,
    }

    # Multi-error mode: analyze multiple incidents
    if args.multi_error_mode:
        if args.disable_log_preprocessing:
            error_contexts = [full_error_log]
        else:
            error_contexts = extract_error_contexts(
                log_file=str(error_log_path),
                window_size_kb=max(1, args.log_window_size_kb),
                max_incidents=max(1, args.max_incidents),
                format_markdown=False,
            )

        all_reports: list[str] = []
        all_reports.append(_render_detected_errors_section(all_detected_errors))
        for incident_index, error_log in enumerate(error_contexts, start=1):
            incident_error_log = error_log
            if secondary_error_context:
                incident_error_log = _truncate_text(
                    f"{incident_error_log}\n\n{secondary_error_context}",
                    max_kb=max(64, args.log_window_size_kb * 2),
                )

            result = run_workflow(error_log=incident_error_log, **workflow_kwargs)

            should_recheck = (
                not args.disable_log_preprocessing
                and (result.confidence is None or result.confidence < max(0.0, min(1.0, args.low_confidence_threshold)))
            )
            if should_recheck:
                primary_timestamp = _extract_primary_timestamp(incident_error_log)
                if primary_timestamp:
                    lookback = get_low_confidence_lookback(
                        primary_timestamp=primary_timestamp,
                        lookback_minutes=5,
                        format_markdown=False,
                    )
                    if not lookback.startswith("No active log context") and not lookback.startswith("Invalid"):
                        enriched_error_log = _truncate_text(f"{incident_error_log}\n\n{lookback}", max_kb=max(64, args.log_window_size_kb * 2))
                        second_pass = run_workflow(error_log=enriched_error_log, **workflow_kwargs)
                        if (second_pass.confidence or 0.0) >= (result.confidence or 0.0):
                            result = second_pass
                            incident_error_log = enriched_error_log

            # Build report for this incident
            error_explanation = (
                result.findings[0]
                if result.findings
                else _extract_error_explanation(
                    error_log=incident_error_log,
                    findings=result.findings,
                    summary=result.rca_summary,
                )
            )

            if not error_explanation or error_explanation == "N/A":
                error_explanation = "An application failure was detected from the provided error log, but a precise cause line could not be extracted."

            summary_text = result.rca_summary
            if not summary_text:
                summary_text = (
                    "RCA could not be fully generated from source context in this run. "
                    "A fallback response is provided using available error-log signals."
                )

            summary_text = _sanitize_user_text(summary_text)
            error_explanation = _sanitize_user_text(error_explanation)

            summary_with_confidence = summary_text
            if result.confidence is not None:
                summary_with_confidence = f"{summary_with_confidence}\n\nConfidence: {result.confidence:.2f}"
            else:
                summary_with_confidence = f"{summary_with_confidence}\n\nConfidence: 0.30"

            findings = result.findings if result.findings else _build_fallback_findings(error_explanation, result.errors)
            findings = [_sanitize_user_text(item) for item in findings if _sanitize_user_text(item)]
            remediation_steps = (
                result.remediation_steps
                if result.remediation_steps
                else _build_fallback_remediations(result.errors)
            )
            remediation_steps = _sanitize_remediation_steps(remediation_steps)

            # Add incident header
            incident_header = f"## Incident {incident_index} of {len(error_contexts)}"
            all_reports.append(incident_header)

            report_sections = [
                _render_text_section("Explained Error", error_explanation),
                _render_text_section("RCA Summary", summary_with_confidence),
                _render_bullet_section("Findings", findings),
                _render_bullet_section("Remediation Steps", remediation_steps),
            ]

            all_reports.extend(report_sections)

        print("\n\n".join(all_reports))
        return

    # Single-error mode: analyze primary incident only (existing behavior)
    if args.disable_log_preprocessing:
        error_log = full_error_log
    else:
        error_log = extract_error_context(
            log_file=str(error_log_path),
            window_size_kb=max(1, args.log_window_size_kb),
            format_markdown=False,
        )

    if secondary_error_context:
        error_log = _truncate_text(
            f"{error_log}\n\n{secondary_error_context}",
            max_kb=max(64, args.log_window_size_kb * 2),
        )

    result = run_workflow(error_log=error_log, **workflow_kwargs)

    should_recheck = (
        not args.disable_log_preprocessing
        and (result.confidence is None or result.confidence < max(0.0, min(1.0, args.low_confidence_threshold)))
    )
    if should_recheck:
        primary_timestamp = _extract_primary_timestamp(error_log)
        if primary_timestamp:
            lookback = get_low_confidence_lookback(
                primary_timestamp=primary_timestamp,
                lookback_minutes=5,
                format_markdown=False,
            )
            if not lookback.startswith("No active log context") and not lookback.startswith("Invalid"):
                enriched_error_log = _truncate_text(f"{error_log}\n\n{lookback}", max_kb=max(64, args.log_window_size_kb * 2))
                second_pass = run_workflow(error_log=enriched_error_log, **workflow_kwargs)
                if (second_pass.confidence or 0.0) >= (result.confidence or 0.0):
                    result = second_pass
                    error_log = enriched_error_log

    error_explanation = (
        result.findings[0]
        if result.findings
        else _extract_error_explanation(
            error_log=error_log,
            findings=result.findings,
            summary=result.rca_summary,
        )
    )

    if not error_explanation or error_explanation == "N/A":
        error_explanation = "An application failure was detected from the provided error log, but a precise cause line could not be extracted."

    summary_text = result.rca_summary
    if not summary_text:
        summary_text = (
            "RCA could not be fully generated from source context in this run. "
            "A fallback response is provided using available error-log signals."
        )

    summary_text = _sanitize_user_text(summary_text)
    error_explanation = _sanitize_user_text(error_explanation)

    summary_with_confidence = summary_text
    if result.confidence is not None:
        summary_with_confidence = f"{summary_with_confidence}\n\nConfidence: {result.confidence:.2f}"
    else:
        summary_with_confidence = f"{summary_with_confidence}\n\nConfidence: 0.30"

    findings = result.findings if result.findings else _build_fallback_findings(error_explanation, result.errors)
    findings = [_sanitize_user_text(item) for item in findings if _sanitize_user_text(item)]
    remediation_steps = (
        result.remediation_steps
        if result.remediation_steps
        else _build_fallback_remediations(result.errors)
    )
    remediation_steps = _sanitize_remediation_steps(remediation_steps)

    report_sections = [
        _render_detected_errors_section(all_detected_errors),
        _render_text_section("Explained Error", error_explanation),
        _render_text_section("RCA Summary", summary_with_confidence),
        _render_bullet_section("Findings", findings),
        _render_bullet_section("Remediation Steps", remediation_steps),
    ]

    print("\n\n".join(report_sections))


if __name__ == "__main__":
    main()
