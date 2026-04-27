# WSO2 AI Agent

Python-based AI agent for WSO2 error log analysis, GitHub source retrieval, and root cause analysis using LangGraph + Gemini.

## Requirements
- Python virtual environment at `.venv`
- `GOOGLE_API_KEY` for Gemini access
- Optional `GITHUB_TOKEN` for higher GitHub API limits

## Quick start
1. Install dependencies:
   - `pip install -r requirements.txt`
2. Set environment variables from [.env.example](.env.example)
3. Run the sample workflow:
   - `./scripts/run_sample_rca.sh`

## File structure
```text
AI_AGENT/
├── .gitignore
├── README.md
├── requirements.txt
├── config/
│   ├── package_repo_map.json
│   └── wso2_repo_catalog.json
├── examples/
│   ├── sample_error.log
│   └── wso2_carbon.log
├── scripts/
│   ├── generate_package_repo_map.py
│   ├── run_sample_rca.sh
│   └── __pycache__/
└── src/
    └── wso2_ai_agent/
        ├── __init__.py
        ├── agents.py
        ├── demo.py
        ├── graph.py
        ├── log_parser_tool.py
        ├── main.py
        ├── state.py
        ├── tools.py
        └── __pycache__/
```

## File descriptions

### Root
- `.gitignore`: Ignores local runtime files such as `.env`, virtual environments, and Python cache artifacts.
- `README.md`: Project documentation, setup, CLI usage, output format, and troubleshooting guidance.
- `requirements.txt`: Python dependencies for LangGraph orchestration, Gemini integration, GitHub access, and utility libraries.

### Configuration (`config/`)
- `config/package_repo_map.json`: Package-prefix to GitHub repository mapping used to resolve stack-trace packages to source repos.
- `config/wso2_repo_catalog.json`: Catalog of WSO2 repository slugs used for heuristic repository fallback matching.

### Examples (`examples/`)
- `examples/sample_error.log`: Compact sample error log used for quick default RCA runs.
- `examples/wso2_carbon.log`: Larger Carbon runtime log sample for broader parsing and incident extraction behavior.

### Scripts (`scripts/`)
- `scripts/generate_package_repo_map.py`: Generates `package_repo_map.json` from repository catalog plus curated overrides.
- `scripts/run_sample_rca.sh`: One-command runner that validates environment variables and executes the sample RCA flow.

### Source (`src/wso2_ai_agent/`)
- `src/wso2_ai_agent/__init__.py`: Package marker/module docstring.
- `src/wso2_ai_agent/agents.py`: LLM-specific prompt construction, invocation, timeout/retry handling, and focus-line inference logic.
- `src/wso2_ai_agent/demo.py`: Small programmatic demo that runs the workflow against sample input and prints JSON.
- `src/wso2_ai_agent/graph.py`: LangGraph workflow definition and node orchestration (`parse_log -> map_repo -> fetch_snippet -> rca`) including fallbacks.
- `src/wso2_ai_agent/log_parser_tool.py`: Streaming log parser and helper tools for extracting primary/multi-incident windows, timestamp lookups, and error summaries.
- `src/wso2_ai_agent/main.py`: CLI entrypoint, argument parsing, preprocessing, workflow execution, low-confidence re-check, and final report rendering.
- `src/wso2_ai_agent/state.py`: Pydantic state and data models shared across workflow nodes.
- `src/wso2_ai_agent/tools.py`: GitHub/source-resolution utilities for stack-frame parsing, repo mapping, file path resolution, and code snippet retrieval.

### Local runtime files (not part of source logic)
- `.env`: Local environment variable file for secrets/config (for example `GOOGLE_API_KEY`, `GITHUB_TOKEN`).
- `.DS_Store`: macOS Finder metadata file.

## Simplest commands
- One-command sample run:
   - `./scripts/run_sample_rca.sh`
- Zero-argument Python run (uses sample log + default refs/map):
   - `python -m src.wso2_ai_agent.main`

## Sample assets
- Sample log: [examples/sample_error.log](examples/sample_error.log)
- Package map: [config/package_repo_map.json](config/package_repo_map.json)

## Direct CLI usage  
Run the agent directly with your own log file:
- `/Users/Thirani/Work/AI_AGENT/.venv/bin/python -m src.wso2_ai_agent.main --error-log-file /path/to/error.log --target-ref v9.28.0 --fallback-ref master --package-map-file /Users/Thirani/Work/AI_AGENT/config/package_repo_map.json`

## Output
The CLI (`python -m src.wso2_ai_agent.main`) prints a **human-readable Markdown-style report**, not raw JSON.

### Single-error mode output (default)
The report includes these sections:
- `All Detected Errors`
- `Explained Error`
- `RCA Summary` (includes confidence)
- `Findings`
- `Remediation Steps`

### Multi-error mode output (`--multi-error-mode`)
The report starts with:
- `All Detected Errors`

Then, for each extracted incident:
- `Incident <n> of <N>`
- `Explained Error`
- `RCA Summary`
- `Findings`
- `Remediation Steps`

### Programmatic output (JSON)
If you call `run_workflow(...)` directly (for example via `src/wso2_ai_agent/demo.py`), it returns an `AgentState` object that can be serialized as JSON (`result.model_dump_json(...)`).

That programmatic state includes fields such as:
- `parsed_frame`
- `repo_target`
- `code_snippet`
- `rca_summary`
- `confidence`
- `findings`
- `remediation_steps`
- `assumptions`
- `metadata`
- `errors`

### Focus line inference modes
After repository + source path resolution, the agent must choose a **focus line** in code for detailed RCA.

It can use one of two modes:

1. `llm_source_inference`
   - Uses the LLM to select the most likely failing line from a method/class-focused code window.
   - Considers stack trace context + code semantics.
   - Output includes LLM details such as selected line, confidence, and short reason.

2. `heuristic_source_inference`
   - Deterministic fallback when LLM output is missing/invalid/out-of-range.
   - Uses rule-based logic (method/class matching + exception/risky-pattern scan).
   - Output includes heuristic focus line only.

### Why some `line_resolution` fields may be missing
- When mode is `heuristic_source_inference`, LLM-specific fields are intentionally omitted.
- This is expected and means fallback logic was used successfully.

### Low-confidence re-check
- In CLI mode, if confidence is below `--low-confidence-threshold` (default `0.6`), the tool can fetch a 5-minute timestamp lookback and run one additional pass.

### RCA section
`rca` is generated by the LLM using:
- the full error log,
- code context around the focus line,
- repository/path/ref metadata.

It includes:
- `summary`
- `confidence`
- `findings`
- `remediation_steps`
- `assumptions`

## Troubleshooting
- Error: `map_repo_node: 'No repository mapping found for package: ...'`
   - Add the missing package prefix to [config/package_repo_map.json](config/package_repo_map.json) and rerun.
   - Example mapping for Synapse logs: `"org.apache.synapse": "wso2/wso2-synapse"`
