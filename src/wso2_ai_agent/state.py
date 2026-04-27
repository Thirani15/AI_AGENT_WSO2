from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class StackFrame(BaseModel):
    """Represents a parsed Java stack frame from a Carbon/WSO2 error log."""

    package: str = Field(..., description="Fully qualified package path")
    class_name: str = Field(..., description="Simple class name from stack trace")
    method_name: str = Field(..., description="Method name from stack trace")
    file_name: str = Field(..., description="Source file from stack trace")
    line_number: int = Field(..., ge=1, description="Line number in source file")
    raw_line: str = Field(..., description="Original raw stack trace line")


class RepoTarget(BaseModel):
    """Resolved repository target for source retrieval."""

    package_prefix: str = Field(..., description="Matched package prefix")
    github_slug: str = Field(..., description="GitHub repo slug, e.g., wso2/carbon-apimgt")
    git_ref: str = Field(..., description="Tag/branch/commit used for lookup")


class CodeSnippet(BaseModel):
    """Code context fetched around the suspected error line."""

    path: str = Field(..., description="File path in repository")
    start_line: int = Field(..., ge=1)
    end_line: int = Field(..., ge=1)
    focus_line: int = Field(..., ge=1)
    content: str = Field(..., description="Fetched code snippet")
    repository: str = Field(..., description="GitHub slug")
    ref: str = Field(..., description="Git reference used")
    url: str | None = Field(default=None, description="Optional URL to file/blob")


class AgentState(BaseModel):
    """LangGraph state shared between parsing, retrieval, and RCA nodes."""

    error_log: str = Field(..., description="Raw incoming WSO2 error log")
    target_ref: str = Field(..., description="Target Git tag/version to inspect")

    parsed_frame: StackFrame | None = None
    repo_target: RepoTarget | None = None
    code_snippet: CodeSnippet | None = None

    findings: list[str] = Field(default_factory=list)
    remediation_steps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    rca_summary: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    metadata: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
