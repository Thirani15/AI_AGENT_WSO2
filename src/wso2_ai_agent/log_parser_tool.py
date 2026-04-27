from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
import re

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


ERROR_KEYWORDS = ("ERROR", "FATAL", "Exception", "Caused by")
TIMESTAMP_PATTERN = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{3,6})?)"
)
WSO2_LINE_PATTERN = re.compile(
    r"^\s*(?:TID:\s*\[[^\]]*\]\s*\[[^\]]*\]\s*)?"
    r"\[(?P<timestamp>[^\]]+)\]\s+"
    r"(?P<level>TRACE|DEBUG|INFO|WARN|ERROR|FATAL)\s+"
    r"\{(?P<thread>[^}]*)\}\s+-\s+(?P<message>.*)$"
)
STACK_FRAME_LINE_PATTERN = re.compile(r"^\s*at\s+[\w$.]+\([\w$.]+:\d+\)\s*$")


_ACTIVE_PARSER: "StreamingLogParser | None" = None


def _parse_timestamp(value: str) -> datetime | None:
    cleaned = value.strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S,%f",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S,%f",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def _extract_timestamp_from_line(line: str) -> datetime | None:
    match = TIMESTAMP_PATTERN.search(line)
    if not match:
        return None
    return _parse_timestamp(match.group("ts"))


def _extract_structured_parts(line: str) -> tuple[str, str, str, str]:
    match = WSO2_LINE_PATTERN.match(line.strip())
    if match:
        ts = match.group("timestamp").strip()
        thread = match.group("thread").strip() or "-"
        level = match.group("level").strip()
        message = match.group("message").strip()
        return ts, thread, level, message

    timestamp = "-"
    parsed = _extract_timestamp_from_line(line)
    if parsed is not None:
        timestamp = parsed.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]

    level = next((keyword for keyword in ("FATAL", "ERROR", "WARN", "INFO", "DEBUG", "TRACE") if keyword in line), "LOG")
    return timestamp, "-", level, line.strip()


def _format_markdown_block(lines: list[str], title: str) -> str:
    formatted: list[str] = [f"### {title}", "```markdown"]
    for line in lines:
        timestamp, thread, level, message = _extract_structured_parts(line)
        formatted.append(f"[{timestamp}] [{thread}] [{level}] - {message}")
    formatted.append("```")
    return "\n".join(formatted)


def _truncate_by_kb(text: str, window_size_kb: int) -> str:
    limit = max(1, window_size_kb) * 1024
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text

    accumulator: list[str] = []
    total = 0
    for line in text.splitlines():
        chunk = (line + "\n").encode("utf-8")
        if total + len(chunk) > limit:
            break
        accumulator.append(line)
        total += len(chunk)

    accumulator.append("[...truncated due to window_size_kb limit...]")
    return "\n".join(accumulator)


class StreamingLogParser:
    """Streaming parser that extracts focused error context from large log files."""

    def __init__(self, log_file: str | Path) -> None:
        self.log_file = Path(log_file)

    def _stream_lines(self):
        with self.log_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                yield line.rstrip("\n")

    def _collect_error_candidates(
        self,
        max_incidents: int,
        stop_on_high_score: bool,
    ) -> list[tuple[list[str], str, int, int]]:
        before_window = deque(maxlen=30)
        lines_iter = iter(self._stream_lines())
        candidates: list[tuple[list[str], str, int, int]] = []
        seen_signatures: set[str] = set()
        sequence = 0

        for line in lines_iter:
            if not any(keyword in line for keyword in ERROR_KEYWORDS):
                before_window.append(line)
                continue

            candidate = list(before_window)
            candidate.append(line)

            tail: list[str] = []
            for _ in range(20):
                try:
                    tail_line = next(lines_iter)
                except StopIteration:
                    break
                tail.append(tail_line)

            candidate.extend(tail)

            stack_started = any(STACK_FRAME_LINE_PATTERN.match(item) or item.strip().startswith("Caused by:") for item in tail)
            if stack_started:
                while True:
                    try:
                        extra = next(lines_iter)
                    except StopIteration:
                        break

                    if STACK_FRAME_LINE_PATTERN.match(extra) or extra.strip().startswith("Caused by:"):
                        candidate.append(extra)
                        continue

                    candidate.append(extra)
                    break

            has_stack = any(STACK_FRAME_LINE_PATTERN.match(item) for item in candidate)
            lowered = line.lower()
            score = 0
            if "fatal" in lowered:
                score += 2
            if "exception" in lowered or "caused by" in lowered:
                score += 2
            if has_stack:
                score += 3

            ts = _extract_timestamp_from_line(line)
            ts_value = ts.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3] if ts else "unknown"

            signature = f"{ts_value}|{line.strip()[:240]}"
            if signature not in seen_signatures:
                seen_signatures.add(signature)
                candidates.append((candidate, ts_value, score, sequence))
                sequence += 1

            for pushed in candidate[-30:]:
                before_window.append(pushed)

            if stop_on_high_score and score >= 5:
                break

        if not candidates:
            return []

        selected = sorted(candidates, key=lambda item: (-item[2], item[3]))[: max(1, max_incidents)]
        selected.sort(key=lambda item: item[3])
        return selected

    def extract_error_context(
        self,
        log_file: str,
        window_size_kb: int = 50,
        format_markdown: bool = True,
    ) -> str:
        """Extract primary error window: 30 lines before + primary + 20 lines after."""

        _ = log_file
        _ = log_file
        candidates = self._collect_error_candidates(max_incidents=1, stop_on_high_score=True)
        if not candidates:
            return "No ERROR/FATAL/Exception/Caused by segment found in log."

        best_context, best_timestamp, _, _ = candidates[0]

        if not format_markdown:
            raw = "\n".join(best_context)
            return _truncate_by_kb(raw, window_size_kb=window_size_kb)

        markdown = _format_markdown_block(
            best_context,
            title=f"Summary Segment (primary error at {best_timestamp or 'unknown'})",
        )
        return _truncate_by_kb(markdown, window_size_kb=window_size_kb)

    def extract_error_contexts(
        self,
        log_file: str,
        window_size_kb: int = 50,
        max_incidents: int = 3,
        format_markdown: bool = True,
    ) -> list[str]:
        """Extract top-N incident windows from a single streaming pass."""

        _ = log_file
        candidates = self._collect_error_candidates(
            max_incidents=max(1, max_incidents),
            stop_on_high_score=False,
        )
        if not candidates:
            return ["No ERROR/FATAL/Exception/Caused by segment found in log."]

        segments: list[str] = []
        for index, (context, timestamp, _, _) in enumerate(candidates, start=1):
            if format_markdown:
                rendered = _format_markdown_block(
                    context,
                    title=f"Summary Segment {index} (primary error at {timestamp or 'unknown'})",
                )
            else:
                rendered = "\n".join(context)
            segments.append(_truncate_by_kb(rendered, window_size_kb=window_size_kb))

        return segments

    def get_logs_by_timestamp(self, start_time: str, end_time: str, format_markdown: bool = True) -> str:
        """Fetch log lines in a timestamp range for context-on-demand lookback."""

        start_dt = _parse_timestamp(start_time)
        end_dt = _parse_timestamp(end_time)
        if start_dt is None or end_dt is None:
            return "Invalid timestamp format. Use 'YYYY-MM-DD HH:MM:SS,mmm'."

        if end_dt < start_dt:
            return "Invalid range: end_time must be after start_time."

        matched: list[str] = []
        for line in self._stream_lines():
            ts = _extract_timestamp_from_line(line)
            if ts is None:
                continue
            if start_dt <= ts <= end_dt:
                matched.append(line)

        if not matched:
            return "No log lines found in the given timestamp range."

        if not format_markdown:
            return "\n".join(matched)

        return _format_markdown_block(matched, title=f"Context on Demand ({start_time} -> {end_time})")


def extract_error_context(log_file: str, window_size_kb: int = 50, format_markdown: bool = True) -> str:
    """Module-level entrypoint: stream primary error context and cache parser for on-demand reads."""

    global _ACTIVE_PARSER
    _ACTIVE_PARSER = StreamingLogParser(log_file=log_file)
    return _ACTIVE_PARSER.extract_error_context(
        log_file=log_file,
        window_size_kb=window_size_kb,
        format_markdown=format_markdown,
    )


def extract_error_contexts(
    log_file: str,
    window_size_kb: int = 50,
    max_incidents: int = 3,
    format_markdown: bool = True,
) -> list[str]:
    """Module-level entrypoint for multi-error incident extraction."""

    global _ACTIVE_PARSER
    _ACTIVE_PARSER = StreamingLogParser(log_file=log_file)
    return _ACTIVE_PARSER.extract_error_contexts(
        log_file=log_file,
        window_size_kb=window_size_kb,
        max_incidents=max_incidents,
        format_markdown=format_markdown,
    )


def get_logs_by_timestamp(start_time: str, end_time: str, format_markdown: bool = True) -> str:
    """Module-level entrypoint for contextual lookups after extract_error_context is called."""

    if _ACTIVE_PARSER is None:
        return "No active log context. Call extract_error_context(log_file=...) first."
    return _ACTIVE_PARSER.get_logs_by_timestamp(
        start_time=start_time,
        end_time=end_time,
        format_markdown=format_markdown,
    )


def get_low_confidence_lookback(
    primary_timestamp: str,
    lookback_minutes: int = 5,
    format_markdown: bool = True,
) -> str:
    """Return prior logs when initial confidence is low (default: 5-minute lookback)."""

    if _ACTIVE_PARSER is None:
        return "No active log context. Call extract_error_context(log_file=...) first."

    primary_dt = _parse_timestamp(primary_timestamp)
    if primary_dt is None:
        return "Invalid primary timestamp format. Use 'YYYY-MM-DD HH:MM:SS,mmm'."

    minutes = max(1, int(lookback_minutes))
    start = (primary_dt - timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    end = primary_dt.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    return _ACTIVE_PARSER.get_logs_by_timestamp(
        start_time=start,
        end_time=end,
        format_markdown=format_markdown,
    )


def extract_all_error_lines(log_file: str, max_items: int = 500) -> list[str]:
    """Extract all detected error/fatal/exception lines from the log in order.

    Returns sanitized one-line summaries with timestamp/level/message and de-duplicates
    repeated adjacent signatures while preserving first-seen order.
    """

    parser = StreamingLogParser(log_file=log_file)
    results: list[str] = []
    seen: set[str] = set()

    limit = max(1, max_items)
    for line in parser._stream_lines():
        stripped = line.strip()
        structured = WSO2_LINE_PATTERN.match(stripped)

        include = False
        if structured:
            include = structured.group("level") in {"ERROR", "FATAL", "WARN"}
        else:
            include = stripped.startswith("Caused by:") or "Exception" in stripped

        if not include:
            continue

        timestamp, _, level, message = _extract_structured_parts(line)
        normalized_message = message.strip()
        signature = f"{timestamp}|{level}|{normalized_message}"
        if signature in seen:
            continue

        seen.add(signature)
        results.append(f"[{timestamp}] [{level}] {normalized_message}")
        if len(results) >= limit:
            break

    return results


class ExtractErrorContextArgs(BaseModel):
    window_size_kb: int = Field(default=50, ge=1, le=2048)


class LogsByTimestampArgs(BaseModel):
    start_time: str = Field(description="Inclusive start time, format YYYY-MM-DD HH:MM:SS,mmm")
    end_time: str = Field(description="Inclusive end time, format YYYY-MM-DD HH:MM:SS,mmm")


def build_log_parser_tools(log_file: str | Path) -> list[StructuredTool]:
    """Create LangChain tools for streaming log extraction and on-demand timestamp queries."""

    parser = StreamingLogParser(log_file=log_file)

    def extract_error_context_tool(window_size_kb: int = 50) -> str:
        global _ACTIVE_PARSER
        _ACTIVE_PARSER = parser
        return _ACTIVE_PARSER.extract_error_context(log_file=str(log_file), window_size_kb=window_size_kb)

    def get_logs_by_timestamp_tool(start_time: str, end_time: str) -> str:
        global _ACTIVE_PARSER
        _ACTIVE_PARSER = parser
        return _ACTIVE_PARSER.get_logs_by_timestamp(start_time=start_time, end_time=end_time)

    extract_tool = StructuredTool.from_function(
        func=extract_error_context_tool,
        name="extract_error_context",
        description=(
            "Return a compact primary error summary segment from a large log file using streaming read. "
            "This includes 30 lines before the primary error keyword hit and 20 lines after."
        ),
        args_schema=ExtractErrorContextArgs,
    )

    timestamp_tool = StructuredTool.from_function(
        func=get_logs_by_timestamp_tool,
        name="get_logs_by_timestamp",
        description=(
            "Fetch additional log context by timestamp range. Use this when initial RCA confidence is low "
            "and you need historical context (for example, five minutes before the primary error)."
        ),
        args_schema=LogsByTimestampArgs,
    )

    return [extract_tool, timestamp_tool]
