from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from github import Github
from github.GithubException import GithubException
from pydantic import BaseModel

from .log_parser_tool import build_log_parser_tools


STACK_TRACE_PATTERN = re.compile(
    r"^\s*at\s+(?P<full_class>(?P<package>[\w$.]+)\.(?P<class_name>\w+))"
    r"\.(?P<method>[\w$<>]+)\((?P<file_name>[\w$.]+):(?P<line_number>\d+)\)\s*$"
)


PACKAGE_TO_REPO: dict[str, str] = {
    "org.wso2.carbon.apimgt": "wso2/carbon-apimgt",
    "org.wso2.carbon.identity": "wso2/carbon-identity-framework",
    "org.wso2.carbon.identity.application": "wso2/carbon-identity-framework",
    "org.wso2.carbon.user": "wso2/carbon-kernel",
    "org.wso2.carbon.core": "wso2/carbon-kernel",
    "org.wso2.carbon.registry": "wso2/carbon-registry",
}

DEFAULT_PACKAGE_MAP_PATH = Path(__file__).resolve().parents[2] / "config" / "package_repo_map.json"
DEFAULT_REPO_CATALOG_PATH = Path(__file__).resolve().parents[2] / "config" / "wso2_repo_catalog.json"
PACKAGE_TOKEN_STOPWORDS = {"org", "com", "net", "io", "wso2", "apache", "carbon", "java", "javax"}
DEFAULT_FALLBACK_REPOS = [
    "wso2/carbon-kernel",
    "wso2/carbon-apimgt",
    "wso2/wso2-synapse",
    "wso2/carbon-mediation",
]


class ParsedFrame(BaseModel):
    package: str
    class_name: str
    file_name: str
    line_number: int
    method_name: str
    raw_line: str


class RepoResolution(BaseModel):
    package_prefix: str
    github_slug: str


class SnippetResult(BaseModel):
    repository: str
    ref: str
    path: str
    focus_line: int
    start_line: int
    end_line: int
    content: str
    url: str | None = None


class SourceResolutionResult(BaseModel):
    path: str
    matched_ref: str
    class_candidate: str
    attempts: list[str]


class SourceWindowResult(BaseModel):
    start_line: int
    end_line: int
    content: str


class GitHubSourceTool:
    """GitHub utilities for mapping stack traces to source context."""

    def __init__(
        self,
        github_token: str | None = None,
        package_map: dict[str, str] | None = None,
        package_map_path: str | None = None,
        repo_catalog_path: str | None = None,
        default_window: int = 50,
    ) -> None:
        token = github_token or os.getenv("GITHUB_TOKEN")
        self._has_auth_token = bool(token)
        self.client = Github(login_or_token=token) if token else Github()
        loaded_map = self._load_package_map(package_map_path)
        repo_catalog = self._load_repo_catalog(repo_catalog_path)
        heuristic_map = self._build_heuristic_package_map(repo_catalog)
        merged_map = {**heuristic_map, **PACKAGE_TO_REPO, **loaded_map}
        self.package_map = package_map or merged_map
        self.repo_catalog = repo_catalog
        self.default_window = default_window
        self._repo_cache: dict[str, Any] = {}
        self._tree_cache: dict[tuple[str, str], Any] = {}
        self._rate_limit_cache: tuple[float, int, str] | None = None

    @staticmethod
    def _is_rate_limit_error(exc: GithubException) -> bool:
        message = str(exc).lower()
        return exc.status == 403 and "rate limit" in message

    def _get_repo(self, repo_slug: str):
        self._ensure_rate_limit()
        cached = self._repo_cache.get(repo_slug)
        if cached is not None:
            return cached

        try:
            repo = self.client.get_repo(repo_slug)
        except GithubException as exc:
            if self._is_rate_limit_error(exc):
                raise RuntimeError(
                    "GitHub API rate limit exceeded while accessing repository metadata. "
                    "Set GITHUB_TOKEN in .env and retry."
                ) from exc
            raise

        self._repo_cache[repo_slug] = repo
        return repo

    def _ensure_rate_limit(self) -> None:
        now = time.time()
        cached = self._rate_limit_cache
        if cached and (now - cached[0] < 15):
            remaining = cached[1]
            reset_at = cached[2]
            if remaining > 0:
                return
            raise RuntimeError(
                f"GitHub API rate limit exceeded. Reset at {reset_at}. "
                "Set GITHUB_TOKEN in .env to increase limits and retry."
            )

        try:
            overview = self.client.get_rate_limit()
            budget = getattr(overview, "core", None) or getattr(overview, "rate", None)

            if budget is None:
                return

            remaining = getattr(budget, "remaining", None)
            reset_obj = getattr(budget, "reset", None)
            reset_at = reset_obj.strftime("%Y-%m-%d %H:%M:%S %Z") if reset_obj else "unknown"

            if isinstance(remaining, int):
                self._rate_limit_cache = (now, remaining, reset_at)
            else:
                return

            if remaining <= 0:
                raise RuntimeError(
                    f"GitHub API rate limit exceeded. Reset at {reset_at}. "
                    "Set GITHUB_TOKEN in .env to increase limits and retry."
                )
        except GithubException as exc:
            if self._is_rate_limit_error(exc):
                raise RuntimeError(
                    "GitHub API rate limit exceeded. Set GITHUB_TOKEN in .env to increase limits and retry."
                ) from exc
            raise

    def _get_recursive_tree(self, repo_slug: str, git_ref: str):
        self._ensure_rate_limit()
        cache_key = (repo_slug, git_ref)
        cached = self._tree_cache.get(cache_key)
        if cached is not None:
            return cached

        repo = self._get_repo(repo_slug)
        try:
            commit = repo.get_commit(sha=git_ref)
            tree = repo.get_git_tree(commit.sha, recursive=True)
        except GithubException as exc:
            if self._is_rate_limit_error(exc):
                raise RuntimeError(
                    "GitHub API rate limit exceeded while traversing repository tree. "
                    "Set GITHUB_TOKEN in .env and retry."
                ) from exc
            raise FileNotFoundError(
                f"Unable to inspect repository tree for {repo_slug}@{git_ref}"
            ) from exc

        self._tree_cache[cache_key] = tree
        return tree

    def _load_package_map(self, package_map_path: str | None) -> dict[str, str]:
        configured_path = Path(package_map_path) if package_map_path else DEFAULT_PACKAGE_MAP_PATH
        if not configured_path.exists():
            return {}

        with configured_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Package map JSON must be an object of prefix-to-repo mappings")

        normalized: dict[str, str] = {}
        for key, value in data.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            normalized[key.strip()] = value.strip()

        return normalized

    def _load_repo_catalog(self, repo_catalog_path: str | None) -> list[str]:
        configured_path = Path(repo_catalog_path) if repo_catalog_path else DEFAULT_REPO_CATALOG_PATH
        if not configured_path.exists():
            return []

        with configured_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            raise ValueError("Repository catalog JSON must be an array of repo slugs")

        catalog: list[str] = []
        for item in data:
            if isinstance(item, str) and item.startswith("wso2/"):
                catalog.append(item.strip())
        return catalog

    @staticmethod
    def _build_heuristic_package_map(repo_catalog: list[str]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for slug in repo_catalog:
            repo_name = slug.split("/", maxsplit=1)[1]
            normalized = repo_name.lower().replace("-", ".")
            mapping[f"org.wso2.{normalized}"] = slug

            if repo_name.startswith("carbon-"):
                suffix = repo_name[len("carbon-") :].replace("-", ".")
                mapping[f"org.wso2.carbon.{suffix}"] = slug
            elif repo_name.startswith("identity-"):
                suffix = repo_name[len("identity-") :].replace("-", ".")
                mapping[f"org.wso2.identity.{suffix}"] = slug
            elif repo_name.startswith("product-"):
                suffix = repo_name[len("product-") :].replace("-", ".")
                mapping[f"org.wso2.product.{suffix}"] = slug
            elif repo_name.startswith("wso2-"):
                suffix = repo_name[len("wso2-") :].replace("-", ".")
                mapping[f"org.wso2.{suffix}"] = slug

        return mapping

    @staticmethod
    def build_class_candidates(class_name: str, file_name: str) -> list[str]:
        base_from_class = class_name.split("$")[0]
        base_from_file = file_name.rsplit(".", maxsplit=1)[0]

        candidates = [class_name, base_from_class, base_from_file]
        seen: set[str] = set()
        ordered: list[str] = []
        for item in candidates:
            candidate = item.strip()
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            ordered.append(candidate)

        return ordered

    def parse_stack_trace(self, error_log: str) -> ParsedFrame:
        """Extract package/class/file/line from the first matching stack trace line."""

        for line in error_log.splitlines():
            match = STACK_TRACE_PATTERN.match(line)
            if not match:
                continue

            return ParsedFrame(
                package=match.group("package"),
                class_name=match.group("class_name"),
                file_name=match.group("file_name"),
                line_number=int(match.group("line_number")),
                method_name=match.group("method"),
                raw_line=line.strip(),
            )

        raise ValueError("No Java/Carbon stack frame found in provided error log")

    def parse_stack_frames(self, error_log: str) -> list[ParsedFrame]:
        """Extract all matching Java stack trace frames in log order."""

        frames: list[ParsedFrame] = []
        for line in error_log.splitlines():
            match = STACK_TRACE_PATTERN.match(line)
            if not match:
                continue

            frames.append(
                ParsedFrame(
                    package=match.group("package"),
                    class_name=match.group("class_name"),
                    file_name=match.group("file_name"),
                    line_number=int(match.group("line_number")),
                    method_name=match.group("method"),
                    raw_line=line.strip(),
                )
            )

        return frames

    def map_package_to_repo(self, package_name: str) -> RepoResolution:
        """Map longest matching WSO2 package prefix to repository slug."""

        matched_prefix = ""
        matched_slug = ""

        for prefix, slug in self.package_map.items():
            if package_name.startswith(prefix) and len(prefix) > len(matched_prefix):
                matched_prefix = prefix
                matched_slug = slug

        if not matched_slug:
            raise KeyError(f"No repository mapping found for package: {package_name}")

        return RepoResolution(package_prefix=matched_prefix, github_slug=matched_slug)

    def get_repo_candidates(self, package_name: str, preferred_slug: str | None = None) -> list[str]:
        """Return ordered unique repository candidates for a package.

        Candidates are sorted by longest matching package prefix first, with optional
        preferred repository slug pinned to the front.
        """

        matches: list[tuple[int, str]] = []
        for prefix, slug in self.package_map.items():
            if package_name.startswith(prefix):
                matches.append((len(prefix), slug))

        matches.sort(key=lambda item: item[0], reverse=True)

        ordered: list[str] = []
        seen: set[str] = set()

        if preferred_slug:
            ordered.append(preferred_slug)
            seen.add(preferred_slug)

        for _, slug in matches:
            if slug in seen:
                continue
            seen.add(slug)
            ordered.append(slug)

        fallback_limit = 8 if matches else 12
        for fallback_slug in self._rank_repo_fallbacks(package_name, limit=fallback_limit):
            if fallback_slug in seen:
                continue
            seen.add(fallback_slug)
            ordered.append(fallback_slug)

        return ordered

    def _rank_repo_fallbacks(self, package_name: str, limit: int = 6) -> list[str]:
        tokens = [
            token
            for token in package_name.lower().split(".")
            if token and token not in PACKAGE_TOKEN_STOPWORDS and len(token) > 2
        ]

        scored: list[tuple[int, str]] = []
        for slug in self.repo_catalog:
            repo_name = slug.split("/", maxsplit=1)[1].lower()
            score = 0
            for token in tokens:
                if token in repo_name:
                    score += 2
                if repo_name.startswith(token):
                    score += 1

            if score > 0:
                scored.append((score, slug))

        scored.sort(key=lambda item: item[0], reverse=True)
        ranked = [slug for _, slug in scored[:limit]]

        for default_slug in DEFAULT_FALLBACK_REPOS:
            if default_slug in self.repo_catalog and default_slug not in ranked:
                ranked.append(default_slug)

        return ranked[:limit]

    def resolve_source_path(
        self,
        repo_slug: str,
        class_name: str,
        package_name: str,
        git_ref: str,
    ) -> str:
        """Resolve Java source file path from package/class against a specific git ref."""

        tree = self._get_recursive_tree(repo_slug=repo_slug, git_ref=git_ref)

        expected_suffix = f"{package_name.replace('.', '/')}/{class_name}.java"
        fallback_suffix = f"/{class_name}.java"

        exact_match: str | None = None
        fallback_match: str | None = None

        for entry in tree.tree:
            if entry.type != "blob" or not entry.path.endswith(".java"):
                continue

            if entry.path.endswith(expected_suffix):
                exact_match = entry.path
                break

            if entry.path.endswith(fallback_suffix) and fallback_match is None:
                fallback_match = entry.path

        if exact_match:
            return exact_match

        if fallback_match:
            return fallback_match

        raise FileNotFoundError(
            f"Unable to resolve source path for {package_name}.{class_name} in {repo_slug}@{git_ref}"
        )

    def resolve_source_path_with_fallback(
        self,
        repo_slug: str,
        package_name: str,
        class_candidates: list[str],
        git_refs: list[str],
    ) -> SourceResolutionResult:
        package_candidates = self._build_package_candidates(package_name)
        attempts: list[str] = []

        for ref in git_refs:
            for package_candidate in package_candidates:
                for class_candidate in class_candidates:
                    attempt = f"{repo_slug}@{ref}:{package_candidate}.{class_candidate}"
                    attempts.append(attempt)

                    try:
                        path = self.resolve_source_path(
                            repo_slug=repo_slug,
                            class_name=class_candidate,
                            package_name=package_candidate,
                            git_ref=ref,
                        )
                        return SourceResolutionResult(
                            path=path,
                            matched_ref=ref,
                            class_candidate=class_candidate,
                            attempts=attempts,
                        )
                    except FileNotFoundError:
                        continue

        raise FileNotFoundError(
            "Unable to resolve source path after trying candidates and refs: "
            + "; ".join(attempts)
        )

    @staticmethod
    def _build_package_candidates(package_name: str) -> list[str]:
        candidates = [package_name]

        if package_name.startswith("org.wso2.carbon.identity.tenant.mgt"):
            candidates.append(package_name.replace("org.wso2.carbon.identity.tenant.mgt", "org.wso2.carbon.tenant.mgt", 1))

        if ".identity." in package_name and package_name.startswith("org.wso2.carbon."):
            candidates.append(package_name.replace(".identity.", ".", 1))

        seen: set[str] = set()
        ordered: list[str] = []
        for candidate in candidates:
            normalized = candidate.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            ordered.append(normalized)

        return ordered

    def fetch_code_snippet(
        self,
        repo_slug: str,
        file_path: str,
        error_line: int,
        git_ref: str,
        window: int | None = None,
    ) -> SnippetResult:
        """Fetch focused source context around the error line from a specific git ref."""

        effective_window = window if window is not None else self.default_window
        self._ensure_rate_limit()
        repo = self._get_repo(repo_slug)

        try:
            file_data = repo.get_contents(file_path, ref=git_ref)
        except GithubException as exc:
            if self._is_rate_limit_error(exc):
                raise RuntimeError(
                    "GitHub API rate limit exceeded while fetching file content. "
                    "Set GITHUB_TOKEN in .env and retry."
                ) from exc
            raise FileNotFoundError(
                f"Unable to fetch {file_path} from {repo_slug}@{git_ref}"
            ) from exc

        decoded = base64.b64decode(file_data.content).decode("utf-8", errors="replace")
        lines = decoded.splitlines()

        start_line = max(1, error_line - effective_window)
        end_line = min(len(lines), error_line + effective_window)
        snippet = "\n".join(lines[start_line - 1 : end_line])

        return SnippetResult(
            repository=repo_slug,
            ref=git_ref,
            path=file_path,
            focus_line=error_line,
            start_line=start_line,
            end_line=end_line,
            content=snippet,
            url=f"https://github.com/{repo_slug}/blob/{git_ref}/{file_path}#L{error_line}",
        )

    def fetch_method_context(
        self,
        repo_slug: str,
        file_path: str,
        git_ref: str,
        method_name: str,
        class_name: str,
        padding: int = 6,
        max_lines: int = 220,
    ) -> SourceWindowResult:
        lines = self._fetch_file_lines(repo_slug=repo_slug, file_path=file_path, git_ref=git_ref)
        if not lines:
            return SourceWindowResult(start_line=1, end_line=1, content="")

        method_line = self._find_method_declaration_line(
            lines=lines,
            method_name=method_name,
            class_name=class_name,
        )
        if method_line is None:
            fallback = self._find_class_declaration_line(lines=lines, class_name=class_name) or 1
            start_line = max(1, fallback - padding)
            end_line = min(len(lines), start_line + max_lines - 1)
            snippet = "\n".join(lines[start_line - 1 : end_line])
            return SourceWindowResult(start_line=start_line, end_line=end_line, content=snippet)

        block_end = self._find_method_block_end(lines=lines, method_line=method_line)
        start_line = max(1, method_line - padding)
        end_line = min(len(lines), block_end + padding)

        if end_line - start_line + 1 > max_lines:
            end_line = min(len(lines), start_line + max_lines - 1)

        snippet = "\n".join(lines[start_line - 1 : end_line])
        return SourceWindowResult(start_line=start_line, end_line=end_line, content=snippet)

    def infer_error_line_from_source(
        self,
        repo_slug: str,
        file_path: str,
        git_ref: str,
        method_name: str,
        class_name: str,
    ) -> int:
        """Infer likely failing line from source structure, independent of stack-trace line number."""

        lines = self._fetch_file_lines(repo_slug=repo_slug, file_path=file_path, git_ref=git_ref)
        if not lines:
            return 1

        method_line = self._find_method_declaration_line(
            lines=lines,
            method_name=method_name,
            class_name=class_name,
        )
        if method_line is None:
            class_line = self._find_class_declaration_line(lines=lines, class_name=class_name)
            return class_line if class_line is not None else 1

        block_end = self._find_method_block_end(lines=lines, method_line=method_line)
        likely_failure = self._find_likely_failure_line(
            lines=lines,
            start_line=method_line,
            end_line=block_end,
        )
        return likely_failure if likely_failure is not None else method_line

    def _fetch_file_lines(self, repo_slug: str, file_path: str, git_ref: str) -> list[str]:
        self._ensure_rate_limit()
        repo = self._get_repo(repo_slug)

        try:
            file_data = repo.get_contents(file_path, ref=git_ref)
        except GithubException as exc:
            if self._is_rate_limit_error(exc):
                raise RuntimeError(
                    "GitHub API rate limit exceeded while fetching file content. "
                    "Set GITHUB_TOKEN in .env and retry."
                ) from exc
            raise FileNotFoundError(
                f"Unable to fetch {file_path} from {repo_slug}@{git_ref}"
            ) from exc

        decoded = base64.b64decode(file_data.content).decode("utf-8", errors="replace")
        return decoded.splitlines()

    @staticmethod
    def _find_method_declaration_line(
        lines: list[str],
        method_name: str,
        class_name: str,
    ) -> int | None:
        token = class_name if method_name in {"<init>", "<clinit>"} else method_name
        token = token.replace("$", "")
        if not token:
            return None

        pattern = re.compile(rf"\b{re.escape(token)}\s*\(")
        first_candidate: int | None = None

        for index, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line or line.startswith("//") or line.startswith("*"):
                continue

            if not pattern.search(line):
                continue

            if line.endswith(";") and "->" not in line:
                continue

            if first_candidate is None:
                first_candidate = index

            if any(
                marker in line
                for marker in (
                    "public ",
                    "private ",
                    "protected ",
                    "static ",
                    "synchronized ",
                )
            ):
                return index

        return first_candidate

    @staticmethod
    def _find_class_declaration_line(lines: list[str], class_name: str) -> int | None:
        if not class_name:
            return None

        pattern = re.compile(rf"\b(class|enum|record|interface)\s+{re.escape(class_name)}\b")
        for index, raw_line in enumerate(lines, start=1):
            if pattern.search(raw_line):
                return index
        return None

    @staticmethod
    def _find_method_block_end(lines: list[str], method_line: int) -> int:
        start_index = max(0, method_line - 1)
        depth = 0
        found_open = False

        for index in range(start_index, len(lines)):
            line = lines[index]
            opens = line.count("{")
            closes = line.count("}")

            if opens > 0:
                found_open = True
            if found_open:
                depth += opens
                depth -= closes
                if depth <= 0:
                    return index + 1

        return min(len(lines), method_line + 200)

    @staticmethod
    def _find_likely_failure_line(
        lines: list[str],
        start_line: int,
        end_line: int,
    ) -> int | None:
        patterns = [
            r"\bthrow\b",
            r"\bnew\s+[A-Za-z_][\w$]*Exception\b",
            r"\brequireNonNull\b",
            r"\bassert\b",
            r"\berror\b",
            r"\bfail\b",
        ]

        compiled = [re.compile(pattern) for pattern in patterns]
        start = max(1, start_line)
        end = min(len(lines), max(start, end_line))

        for line_number in range(start, end + 1):
            text = lines[line_number - 1]
            if any(pattern.search(text) for pattern in compiled):
                return line_number

        return None


def build_tools(
    github_token: str | None = None,
    package_map_path: str | None = None,
    repo_catalog_path: str | None = None,
) -> GitHubSourceTool:
    """Factory for graph nodes/agents."""

    return GitHubSourceTool(
        github_token=github_token,
        package_map_path=package_map_path,
        repo_catalog_path=repo_catalog_path,
    )


def build_agent_log_tools(log_file: str) -> list:
    """Factory for streaming log tools used by agent implementations."""

    return build_log_parser_tools(log_file=log_file)
