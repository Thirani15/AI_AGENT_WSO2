from __future__ import annotations

from pathlib import Path

from .graph import run_workflow


def run_sample() -> None:
    root = Path(__file__).resolve().parents[2]
    error_log_file = root / "examples" / "sample_error.log"
    package_map_file = root / "config" / "package_repo_map.json"

    result = run_workflow(
        error_log=error_log_file.read_text(encoding="utf-8"),
        target_ref="v9.28.0",
        package_map_path=str(package_map_file),
        fallback_refs=["master", "main"],
    )

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    run_sample()
