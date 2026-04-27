from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

DEBUGGER_SYSTEM_PROMPT = """
You are the WSO2 Debugger Agent.

Goal:
- Perform root cause analysis by comparing the incoming WSO2 error log and the retrieved code snippet.

Focus Areas (prioritized):
1) OSGi service failures (component activation issues, unsatisfied references, service registration)
2) NullPointerExceptions in handlers/interceptors/listeners
3) Configuration mismatches (deployment.toml, carbon.xml, tenant or API Manager config assumptions)

Instructions:
- Cite probable execution path and exact risky lines from the snippet window.
- Explain why the failure happens in this WSO2 component context.
- Provide 2-4 actionable remediation steps.
- Only provide remediation steps related to software/runtime errors (SQL, database, configuration, service/component logic).
- Never include remediation about AI agent parameters, model settings, timeout knobs, retry knobs, prompt design, or other internal AI system configuration.
- Include confidence (0.0-1.0) and any assumptions.
""".strip()


def build_debugger_llm(
	model: str = "gemini-2.5-flash",
	temperature: float = 0.1,
	timeout_seconds: int = 60,
) -> ChatGoogleGenerativeAI:
	"""Create the Gemini chat model used by the debugger agent."""

	return ChatGoogleGenerativeAI(
		model=model,
		temperature=temperature,
		request_timeout=timeout_seconds,
	)


def build_debugger_prompt(
	error_log: str,
	code_context: str,
	repository: str,
	source_path: str,
	ref: str,
	focus_line: int,
) -> str:
	"""Build a focused RCA prompt with repository and code context."""

	return f"""
Analyze this WSO2 error using the provided code context.

Repository: {repository}
Ref: {ref}
File: {source_path}
Focus line: {focus_line}

Error log:
{error_log}

Code context:
{code_context}

Return JSON with this schema:
{{
  "summary": "short RCA summary",
  "findings": ["finding 1", "finding 2"],
  "confidence": 0.0,
  "assumptions": ["assumption 1"],
  "remediation_steps": ["step 1", "step 2"]
}}
""".strip()


def build_focus_line_prompt(
	error_log: str,
	repository: str,
	source_path: str,
	ref: str,
	class_name: str,
	method_name: str,
	method_context: str,
	start_line: int,
	end_line: int,
) -> str:
	return f"""
Select the single most likely source line causing the runtime failure.

Repository: {repository}
Ref: {ref}
File: {source_path}
Class: {class_name}
Method: {method_name}
Context line range: {start_line}-{end_line}

Error log:
{error_log}

Method-focused code context (line-numbered):
{method_context}

Instructions:
- Pick exactly one line number from the given context range.
- Prioritize lines that throw exceptions, validate critical null/config states, or perform external calls likely to fail.
- Return strict JSON only.

Return JSON:
{{
  "focus_line": 0,
  "confidence": 0.0,
  "reason": "short reason"
}}
""".strip()


def infer_focus_line_with_llm(
	model: str,
	error_log: str,
	repository: str,
	source_path: str,
	ref: str,
	class_name: str,
	method_name: str,
	method_context: str,
	start_line: int,
	end_line: int,
	timeout_seconds: int = 60,
	retry_count: int = 1,
) -> tuple[int | None, float | None, str | None]:
	prompt = build_focus_line_prompt(
		error_log=error_log,
		repository=repository,
		source_path=source_path,
		ref=ref,
		class_name=class_name,
		method_name=method_name,
		method_context=method_context,
		start_line=start_line,
		end_line=end_line,
	)

	try:
		raw_output = invoke_llm_with_retry(
			model=model,
			prompt=prompt,
			timeout_seconds=timeout_seconds,
			retry_count=retry_count,
		)
	except RuntimeError:
		return None, None, None

	payload_match = re.search(r"\{[\s\S]*\}", raw_output)
	if not payload_match:
		return None, None, None

	try:
		payload = json.loads(payload_match.group(0))
	except json.JSONDecodeError:
		return None, None, None

	focus_line = payload.get("focus_line")
	confidence = payload.get("confidence")
	reason = payload.get("reason")

	normalized_confidence: float | None = None
	if isinstance(confidence, (int, float)):
		normalized = float(confidence)
		if 0.0 <= normalized <= 1.0:
			normalized_confidence = normalized
		elif 1.0 < normalized <= 100.0:
			normalized_confidence = normalized / 100.0

	if not isinstance(focus_line, int):
		return None, normalized_confidence, str(reason) if reason else None

	if focus_line < start_line or focus_line > end_line:
		return None, normalized_confidence, str(reason) if reason else None

	return (
		focus_line,
		normalized_confidence,
		str(reason) if reason else None,
	)


def invoke_llm_with_retry(
	model: str,
	prompt: Any,
	timeout_seconds: int = 60,
	retry_count: int = 1,
) -> str:
	llm = build_debugger_llm(model=model, timeout_seconds=timeout_seconds)
	last_error: Exception | None = None

	for _ in range(max(0, retry_count) + 1):
		try:
			response = _invoke_llm_with_timeout(
				llm=llm,
				prompt=prompt,
				timeout_seconds=timeout_seconds,
			)
			return response.content if isinstance(response.content, str) else str(response.content)
		except Exception as exc:  # noqa: BLE001
			last_error = exc

	message = str(last_error) if last_error else "Unknown LLM invocation error"
	raise RuntimeError(f"LLM invocation failed after retries: {message}")


def _invoke_llm_with_timeout(
	llm: ChatGoogleGenerativeAI,
	prompt: Any,
	timeout_seconds: int,
):
	with ThreadPoolExecutor(max_workers=1) as executor:
		future = executor.submit(llm.invoke, prompt)
		try:
			return future.result(timeout=max(1, timeout_seconds))
		except FuturesTimeoutError as exc:
			future.cancel()
			raise RuntimeError(f"LLM invocation timed out after {timeout_seconds}s") from exc
