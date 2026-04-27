from __future__ import annotations

import json
import re
import sys
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .agents import (
    DEBUGGER_SYSTEM_PROMPT,
    build_debugger_llm,
    build_debugger_prompt,
    infer_focus_line_with_llm,
    invoke_llm_with_retry,
)
from .state import AgentState, CodeSnippet, RepoTarget, StackFrame
from .tools import GitHubSourceTool, build_tools


def _extract_json_payload(text: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return {}

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def _next_step(state: AgentState) -> str:
    return "halt" if state.errors else "continue"


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        value = item.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _extract_primary_error_line(error_log: str) -> str:
    for line in error_log.splitlines():
        stripped = line.strip()
        if stripped.startswith("Caused by:"):
            return stripped

    for line in error_log.splitlines():
        stripped = line.strip()
        if "Exception" in stripped or "ERROR" in stripped:
            return stripped

    return "Primary error line not identified"


def _extract_missing_table(error_log: str) -> tuple[str, str] | None:
    match = re.search(r"Table '([^']+)' doesn't exist", error_log)
    if not match:
        return None

    full_name = match.group(1)
    if "." in full_name:
        schema_name, table_name = full_name.split(".", maxsplit=1)
        return schema_name, table_name

    return "unknown_schema", full_name


def _classify_llm_status(failure_reason: str) -> str:
    message = failure_reason.lower()
    if "timed out" in message or "timeout" in message:
        return "Timeout"
    return "Failure"


def _select_rca_code_context(state: AgentState) -> str:
    source_resolution = state.metadata.get("source_resolution", {})
    method_context = source_resolution.get("method_context")
    if isinstance(method_context, str) and method_context.strip():
        return method_context

    return state.code_snippet.content if state.code_snippet else ""


def _build_log_only_snippet(state: AgentState) -> CodeSnippet:
    lines = state.error_log.splitlines()
    excerpt_line_count = min(240, len(lines))
    excerpt = "\n".join(lines[:excerpt_line_count])

    fallback_path = state.parsed_frame.file_name if state.parsed_frame else "unknown_source.java"
    fallback_focus = state.parsed_frame.line_number if state.parsed_frame else 1
    fallback_repo = state.repo_target.github_slug if state.repo_target else "unknown-repo"
    fallback_ref = state.repo_target.git_ref if state.repo_target else state.target_ref

    return CodeSnippet(
        path=fallback_path,
        start_line=1,
        end_line=max(1, excerpt_line_count),
        focus_line=max(1, fallback_focus),
        content=excerpt,
        repository=fallback_repo,
        ref=fallback_ref,
        url=None,
    )


def _fallback_rca_payload(state: AgentState, failure_reason: str) -> dict[str, Any]:
    primary_error = _extract_primary_error_line(state.error_log)
    package_name = state.parsed_frame.package if state.parsed_frame else "unknown package"
    class_name = state.parsed_frame.class_name if state.parsed_frame else "unknown class"
    method_name = state.parsed_frame.method_name if state.parsed_frame else "unknown method"
    source_path = state.code_snippet.path if state.code_snippet else "unknown source path"
    focus_line = state.code_snippet.focus_line if state.code_snippet else None
    focus_line_text = str(focus_line) if focus_line is not None else "unknown"
    missing_table = _extract_missing_table(state.error_log)
    llm_status = _classify_llm_status(failure_reason)

    summary_prefix = (
        "Analysis incomplete due to processing limits. Basic diagnosis follows..."
        if llm_status == "Timeout"
        else "Analysis incomplete due to processing limits. Basic diagnosis follows..."
    )

    if missing_table is not None:
        schema_name, table_name = missing_table
        summary = (
            f"{summary_prefix} "
            "Deterministic RCA identified a database schema issue: "
            f"required table {schema_name}.{table_name} is missing. "
            f"The failure is triggered in {package_name}.{class_name}.{method_name} "
            f"around {source_path}:L{focus_line_text} when governance requests are queried."
        )

        findings = [
            f"Primary error detected: {primary_error}",
            f"The SQL exception explicitly reports missing table: {schema_name}.{table_name}.",
            f"Execution context points to {package_name}.{class_name}.{method_name}.",
            f"Focused source location used for analysis: {source_path}:L{focus_line_text}.",
            "Full language-model RCA could not be completed in time; deterministic fallback was used.",
        ]

        remediation_steps = [
            (
                "Initialize or migrate the API Manager database schema for this runtime "
                "version so governance tables are created."
            ),
            (
                "Verify the configured API Manager datasource points to the intended schema "
                f"({schema_name}) and not a partial/incorrect database."
            ),
            (
                f"Confirm table {table_name} exists in schema {schema_name}; if missing, apply "
                "the official product SQL scripts for your DB vendor/version and rerun startup."
            ),
        ]

        assumptions = [
            "The active datasource credentials have permissions to read/write the target schema.",
            "The stack trace and mapped source path represent the same runtime failure path.",
        ]

        return {
            "rca_summary": summary,
            "findings": findings,
            "remediation_steps": remediation_steps,
            "assumptions": assumptions,
            "confidence": 0.78,
            "metadata": {
                **state.metadata,
                "rca_fallback": {
                    "enabled": True,
                    "reason": failure_reason,
                    "llm_status": llm_status,
                    "detected_issue": "missing_table",
                    "schema": schema_name,
                    "table": table_name,
                },
            },
        }

    summary = (
        f"{summary_prefix} "
        "Fallback RCA generated because LLM response was unavailable. "
        f"The failure is associated with {package_name}.{class_name}.{method_name} "
        f"around {source_path}:L{focus_line_text}."
    )

    findings = [
        f"Primary error detected: {primary_error}",
        f"Execution context points to {package_name}.{class_name}.{method_name}.",
        f"Focused source location used for analysis: {source_path}:L{focus_line_text}.",
        "Full language-model RCA could not be completed in time; deterministic fallback was used.",
    ]

    remediation_steps = [
        "Verify configuration and dependencies implied by the primary error line.",
        "Validate schema/database/resources referenced by the failing component.",
    ]

    assumptions = [
        "Stack trace and mapped source file correctly represent the failing path.",
        "Fallback RCA is less detailed than full LLM-generated RCA.",
    ]

    return {
        "rca_summary": summary,
        "findings": findings,
        "remediation_steps": remediation_steps,
        "assumptions": assumptions,
        "confidence": 0.35,
        "metadata": {
            **state.metadata,
            "rca_fallback": {
                "enabled": True,
                "reason": failure_reason,
                "llm_status": llm_status,
            },
        },
    }


def _progress(enabled: bool, message: str) -> None:
    if not enabled:
        return
    print(f"[progress] {message}", file=sys.stderr, flush=True)


def parse_log_node(state: AgentState, tools: GitHubSourceTool, progress_enabled: bool) -> dict[str, Any]:
    try:
        _progress(progress_enabled, "Parsing stack trace")
        parsed = tools.parse_stack_trace(state.error_log)
        return {
            "parsed_frame": StackFrame(
                package=parsed.package,
                class_name=parsed.class_name,
                method_name=parsed.method_name,
                file_name=parsed.file_name,
                line_number=parsed.line_number,
                raw_line=parsed.raw_line,
            )
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*state.errors, f"parse_log_node: {exc}"]}


def map_repo_node(state: AgentState, tools: GitHubSourceTool, progress_enabled: bool) -> dict[str, Any]:
    if state.parsed_frame is None:
        return {"errors": [*state.errors, "map_repo_node: missing parsed_frame"]}

    try:
        _progress(progress_enabled, "Resolving package to repository")
        mapped = tools.map_package_to_repo(state.parsed_frame.package)
        return {
            "repo_target": RepoTarget(
                package_prefix=mapped.package_prefix,
                github_slug=mapped.github_slug,
                git_ref=state.target_ref,
            )
        }
    except KeyError:
        fallback_candidates = tools.get_repo_candidates(state.parsed_frame.package)
        if not fallback_candidates:
            return {
                "errors": [
                    *state.errors,
                    f"map_repo_node: No repository mapping or fallback candidates found for package: {state.parsed_frame.package}",
                ]
            }

        return {
            "repo_target": RepoTarget(
                package_prefix="__fallback__",
                github_slug=fallback_candidates[0],
                git_ref=state.target_ref,
            ),
            "metadata": {
                **state.metadata,
                "repo_mapping": {
                    "mode": "fallback",
                    "package": state.parsed_frame.package,
                    "fallback_candidates": fallback_candidates,
                },
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*state.errors, f"map_repo_node: {exc}"]}


def fetch_snippet_node(
    state: AgentState,
    tools: GitHubSourceTool,
    fallback_refs: list[str],
    model_name: str,
    enable_llm_focus: bool,
    llm_timeout_seconds: int,
    llm_retry_count: int,
    max_resolution_attempts: int,
    progress_enabled: bool,
) -> dict[str, Any]:
    if state.parsed_frame is None or state.repo_target is None:
        return {"errors": [*state.errors, "fetch_snippet_node: missing parsed_frame or repo_target"]}

    try:
        _progress(progress_enabled, "Resolving source path and selecting focus line")
        refs_to_try = _dedupe_keep_order([state.repo_target.git_ref, *fallback_refs])

        all_frames = tools.parse_stack_frames(state.error_log)
        frame_candidates = [
            state.parsed_frame,
            *[
                StackFrame(
                    package=frame.package,
                    class_name=frame.class_name,
                    method_name=frame.method_name,
                    file_name=frame.file_name,
                    line_number=frame.line_number,
                    raw_line=frame.raw_line,
                )
                for frame in all_frames
            ],
        ]
        seen_frame_keys: set[str] = set()
        unique_frames: list[StackFrame] = []
        for frame in frame_candidates:
            key = f"{frame.package}.{frame.class_name}:{frame.line_number}"
            if key in seen_frame_keys:
                continue
            seen_frame_keys.add(key)
            unique_frames.append(frame)

        source_resolution = None
        snippet = None
        matched_repo = ""
        matched_frame = None
        selected_method_context = ""
        all_attempts: list[str] = []
        all_repo_candidates: list[str] = []
        blocking_errors: list[str] = []
        resolution_attempts = 0
        attempt_budget_reached = False
        attempted_repo_class_pairs: set[tuple[str, str]] = set()

        for frame in unique_frames:
            class_candidates = tools.build_class_candidates(
                class_name=frame.class_name,
                file_name=frame.file_name,
            )
            repo_candidates = tools.get_repo_candidates(
                package_name=frame.package,
                preferred_slug=state.repo_target.github_slug,
            )
            if not repo_candidates:
                repo_candidates = [state.repo_target.github_slug]

            for repo_slug in repo_candidates:
                if resolution_attempts >= max_resolution_attempts:
                    attempt_budget_reached = True
                    break

                pair = (repo_slug, frame.class_name)
                if pair in attempted_repo_class_pairs:
                    continue

                attempted_repo_class_pairs.add(pair)

                if repo_slug not in all_repo_candidates:
                    all_repo_candidates.append(repo_slug)

                resolution_attempts += 1
                _progress(
                    progress_enabled,
                    f"Source resolution attempt {resolution_attempts}/{max_resolution_attempts}: {repo_slug} for {frame.class_name}",
                )
                try:
                    resolution = tools.resolve_source_path_with_fallback(
                        repo_slug=repo_slug,
                        package_name=frame.package,
                        class_candidates=class_candidates,
                        git_refs=refs_to_try,
                    )
                    all_attempts.extend(resolution.attempts)

                    method_context = tools.fetch_method_context(
                        repo_slug=repo_slug,
                        file_path=resolution.path,
                        git_ref=resolution.matched_ref,
                        method_name=frame.method_name,
                        class_name=frame.class_name,
                    )

                    numbered_context = "\n".join(
                        f"{method_context.start_line + index}: {line}"
                        for index, line in enumerate(method_context.content.splitlines())
                    )

                    llm_focus_line = None
                    llm_focus_confidence = None
                    llm_focus_reason = None
                    if enable_llm_focus:
                        llm_focus_line, llm_focus_confidence, llm_focus_reason = infer_focus_line_with_llm(
                            model=model_name,
                            error_log=state.error_log,
                            repository=repo_slug,
                            source_path=resolution.path,
                            ref=resolution.matched_ref,
                            class_name=frame.class_name,
                            method_name=frame.method_name,
                            method_context=numbered_context,
                            start_line=method_context.start_line,
                            end_line=method_context.end_line,
                            timeout_seconds=llm_timeout_seconds,
                            retry_count=llm_retry_count,
                        )

                    heuristic_focus_line = tools.infer_error_line_from_source(
                        repo_slug=repo_slug,
                        file_path=resolution.path,
                        git_ref=resolution.matched_ref,
                        method_name=frame.method_name,
                        class_name=frame.class_name,
                    )

                    selected_focus_line = llm_focus_line if llm_focus_line is not None else heuristic_focus_line

                    fetched = tools.fetch_code_snippet(
                        repo_slug=repo_slug,
                        file_path=resolution.path,
                        error_line=selected_focus_line,
                        git_ref=resolution.matched_ref,
                        window=50,
                    )

                    source_resolution = resolution
                    snippet = fetched
                    matched_repo = repo_slug
                    matched_frame = frame
                    selected_method_context = numbered_context
                    break
                except RuntimeError as exc:
                    message = str(exc)
                    if (
                        "GITHUB_TOKEN" in message
                        or "rate limit" in message.lower()
                        or "rate-limit" in message.lower()
                    ):
                        blocking_errors.append(message)
                        continue
                    continue
                except Exception:  # noqa: BLE001
                    continue

            if source_resolution is not None and snippet is not None:
                break

            if attempt_budget_reached:
                break

        if source_resolution is None or snippet is None or matched_frame is None:
            if blocking_errors:
                raise RuntimeError(blocking_errors[0])

            failure_reason = (
                f"Source resolution attempt budget reached ({max_resolution_attempts}) without a match"
                if attempt_budget_reached
                else "Unable to resolve source path after trying repository candidates: " + ", ".join(all_repo_candidates)
            )

            degraded_snippet = _build_log_only_snippet(state)
            fallback_frame = state.parsed_frame if state.parsed_frame is not None else matched_frame

            return {
                "parsed_frame": fallback_frame,
                "code_snippet": degraded_snippet,
                "metadata": {
                    **state.metadata,
                    "source_resolution": {
                        "attempts": all_attempts,
                        "repo_candidates": all_repo_candidates,
                        "matched_repo": None,
                        "matched_ref": None,
                        "class_candidate": None,
                        "matched_frame": {
                            "package": fallback_frame.package if fallback_frame else "unknown",
                            "class_name": fallback_frame.class_name if fallback_frame else "unknown",
                            "method_name": fallback_frame.method_name if fallback_frame else "unknown",
                            "file_name": fallback_frame.file_name if fallback_frame else "unknown",
                            "line_number": fallback_frame.line_number if fallback_frame else 1,
                            "raw_line": fallback_frame.raw_line if fallback_frame else "unknown",
                        },
                        "line_resolution": {
                            "mode": "log_only_fallback",
                            "focus_line": degraded_snippet.focus_line,
                            "heuristic_focus_line": None,
                            "llm_focus_line": None,
                            "llm_confidence": None,
                            "llm_reason": None,
                            "llm_focus_enabled": enable_llm_focus,
                        },
                        "method_context": "",
                        "resolution_attempt_count": resolution_attempts,
                        "degraded": True,
                        "degraded_reason": failure_reason,
                    },
                },
            }

        return {
            "parsed_frame": matched_frame,
            "code_snippet": CodeSnippet(
                path=snippet.path,
                start_line=snippet.start_line,
                end_line=snippet.end_line,
                focus_line=snippet.focus_line,
                content=snippet.content,
                repository=snippet.repository,
                ref=snippet.ref,
                url=snippet.url,
            ),
            "metadata": {
                **state.metadata,
                "source_resolution": {
                    "attempts": all_attempts,
                    "repo_candidates": all_repo_candidates,
                    "matched_repo": matched_repo,
                    "matched_ref": source_resolution.matched_ref,
                    "class_candidate": source_resolution.class_candidate,
                    "matched_frame": {
                        "package": matched_frame.package,
                        "class_name": matched_frame.class_name,
                        "method_name": matched_frame.method_name,
                        "file_name": matched_frame.file_name,
                        "line_number": matched_frame.line_number,
                        "raw_line": matched_frame.raw_line,
                    },
                    "line_resolution": {
                        "mode": "llm_source_inference" if llm_focus_line is not None else "heuristic_source_inference",
                        "focus_line": snippet.focus_line,
                        "heuristic_focus_line": heuristic_focus_line,
                        "llm_focus_line": llm_focus_line,
                        "llm_confidence": llm_focus_confidence,
                        "llm_reason": llm_focus_reason,
                        "llm_focus_enabled": enable_llm_focus,
                    },
                    "method_context": selected_method_context,
                    "resolution_attempt_count": resolution_attempts,
                },
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {"errors": [*state.errors, f"fetch_snippet_node: {exc}"]}


def rca_node(
    state: AgentState,
    model_name: str,
    llm_timeout_seconds: int,
    llm_retry_count: int,
    progress_enabled: bool,
) -> dict[str, Any]:
    if state.code_snippet is None:
        return {"errors": [*state.errors, "rca_node: missing code_snippet"]}

    try:
        _progress(progress_enabled, "Generating RCA via LLM")
        prompt = build_debugger_prompt(
            error_log=state.error_log,
            code_context=_select_rca_code_context(state),
            repository=state.code_snippet.repository,
            source_path=state.code_snippet.path,
            ref=state.code_snippet.ref,
            focus_line=state.code_snippet.focus_line,
        )
        raw_output = invoke_llm_with_retry(
            model=model_name,
            prompt=[
                SystemMessage(content=DEBUGGER_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
            timeout_seconds=llm_timeout_seconds,
            retry_count=llm_retry_count,
        )
        payload = _extract_json_payload(raw_output)

        findings = payload.get("findings") or []
        remediation = payload.get("remediation_steps") or []
        assumptions = payload.get("assumptions") or []
        summary = payload.get("summary") or raw_output
        confidence = payload.get("confidence")

        return {
            "rca_summary": summary,
            "findings": findings if isinstance(findings, list) else [],
            "remediation_steps": remediation if isinstance(remediation, list) else [],
            "assumptions": assumptions if isinstance(assumptions, list) else [],
            "confidence": confidence if isinstance(confidence, (int, float)) else None,
        }
    except Exception as exc:  # noqa: BLE001
        return _fallback_rca_payload(state, str(exc))


def build_workflow(
    github_token: str | None = None,
    package_map_path: str | None = None,
    repo_catalog_path: str | None = None,
    model_name: str = "gemini-1.5-pro",
    fallback_refs: list[str] | None = None,
    enable_llm_focus: bool = True,
    llm_timeout_seconds: int = 60,
    llm_retry_count: int = 1,
    rca_timeout_seconds: int | None = None,
    max_resolution_attempts: int = 24,
    progress_enabled: bool = False,
):
    tools = build_tools(
        github_token=github_token,
        package_map_path=package_map_path,
        repo_catalog_path=repo_catalog_path,
    )
    refs = fallback_refs or []
    effective_rca_timeout_seconds = rca_timeout_seconds if rca_timeout_seconds is not None else llm_timeout_seconds
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_log", lambda state: parse_log_node(state, tools, progress_enabled))
    workflow.add_node("map_repo", lambda state: map_repo_node(state, tools, progress_enabled))
    workflow.add_node(
        "fetch_snippet",
        lambda state: fetch_snippet_node(
            state,
            tools,
            refs,
            model_name,
            enable_llm_focus,
            llm_timeout_seconds,
            llm_retry_count,
            max_resolution_attempts,
            progress_enabled,
        ),
    )
    workflow.add_node(
        "rca",
        lambda state: rca_node(
            state,
            model_name,
            effective_rca_timeout_seconds,
            llm_retry_count,
            progress_enabled,
        ),
    )

    workflow.add_edge(START, "parse_log")
    workflow.add_conditional_edges(
        "parse_log",
        _next_step,
        {
            "continue": "map_repo",
            "halt": END,
        },
    )
    workflow.add_conditional_edges(
        "map_repo",
        _next_step,
        {
            "continue": "fetch_snippet",
            "halt": END,
        },
    )
    workflow.add_conditional_edges(
        "fetch_snippet",
        _next_step,
        {
            "continue": "rca",
            "halt": END,
        },
    )
    workflow.add_edge("rca", END)

    return workflow.compile()


def run_workflow(
    error_log: str,
    target_ref: str,
    github_token: str | None = None,
    package_map_path: str | None = None,
    repo_catalog_path: str | None = None,
    model_name: str = "gemini-1.5-pro",
    fallback_refs: list[str] | None = None,
    enable_llm_focus: bool = True,
    llm_timeout_seconds: int = 60,
    llm_retry_count: int = 1,
    rca_timeout_seconds: int | None = None,
    max_resolution_attempts: int = 24,
    progress_enabled: bool = False,
) -> AgentState:
    refs = fallback_refs or []
    app = build_workflow(
        github_token=github_token,
        package_map_path=package_map_path,
        repo_catalog_path=repo_catalog_path,
        model_name=model_name,
        fallback_refs=refs,
        enable_llm_focus=enable_llm_focus,
        llm_timeout_seconds=llm_timeout_seconds,
        llm_retry_count=llm_retry_count,
        rca_timeout_seconds=rca_timeout_seconds,
        max_resolution_attempts=max_resolution_attempts,
        progress_enabled=progress_enabled,
    )
    initial = AgentState(
        error_log=error_log,
        target_ref=target_ref,
        metadata={"fallback_refs": refs},
    )
    result = app.invoke(initial.model_dump())
    return AgentState.model_validate(result)
