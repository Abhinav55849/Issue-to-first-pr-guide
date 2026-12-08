# Issue-to-First-PR Guide

A transparent, security-hardened AI agent that helps beginner open-source contributors understand real GitHub issues, inspect repository context, build evidence-labeled implementation plans, validate proposed unified diffs, optionally run approved local tests, and export an honest contribution report.

![GitHub Theme](https://img.shields.io/badge/UI-GitHub%20Dark%20Theme-161b22?style=flat&logo=github)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat&logo=streamlit)
![Gemma](https://img.shields.io/badge/AI-Gemma%20%2F%20google--genai-purple?style=flat)

---

## Architecture Overview

```mermaid
flowchart TD
    UI["Streamlit UI (app.py)"] -->|"Issue URL or Offline Demo"| Agent["Agent Loop (agent.py, max 8 iterations)"]
    Agent -->|"JSON Action Protocol"| Registry["Allowlisted Tool Registry (10 tools)"]
    Registry -->|"read_only"| GitHub["GitHub REST API + ETag Cache (github_utils.py)"]
    Registry -->|"needs_approval (local state)"| Plan["Plan & Evidence Verification"]
    Agent -->|"Proposed Unified Diff"| DiffVal["Patch Validator (diff_validator.py)"]
    DiffVal -->|"git apply --check (temp clone/snapshot, max 2 fixes)"| DiffRes["Patch Status + Disclaimer"]
    UI -->|"Explicit User Approval (Local Mode Only)"| LocalVal["Local Test Runner (local_validator.py)"]
    LocalVal -->|"Pinned temp clone + sanitized env + allowlist"| TestRes["Actual Test Output or NOT RUN"]
    Plan --> Report["11-Section Report Builder (report_builder.py)"]
    DiffRes --> Report
    TestRes --> Report
    Report --> Download["Downloadable Markdown Report"]
```

---

## Agent Workflow & Tool Registry

The agent (`agent.py`) runs a bounded loop (maximum **8 iterations**, at most **2 retries per tool**, and **1 JSON repair prompt** on malformed responses) using a constrained JSON action protocol:

```json
{"action": "tool_name", "args": {"param": "value"}}
```

| Tool Name | Permission | Purpose |
| :--- | :--- | :--- |
| `get_issue` | `read_only` | Fetch issue title, body, state, labels, assignees, and bounded comments |
| `get_repo_meta` | `read_only` | Fetch language, stars, license, default branch, archived flag, and `pushed_at` |
| `get_readme` | `read_only` | Retrieve repository README content (bounded & truncated with warnings) |
| `get_contributing` | `read_only` | Locate and read `CONTRIBUTING.*` guidance |
| `get_file_tree` | `read_only` | Fetch recursive blob tree and rank candidate files |
| `search_files` | `read_only` | Search paths and bounded candidate file contents (`max_candidates=8`) |
| `fetch_file` | `read_only` | Fetch a verified repository file with traversal blocking and 100 KB size cap |
| `check_existing_prs` | `read_only` | Check open PRs for references to the target issue |
| `create_plan` | `needs_approval` | Record plan (`easy`/`medium`/`hard`, evidence reasons, uncertainty note, tree-verified paths) |
| `summarize_results` | `needs_approval` | Validate and store final contribution guide; never fabricates test passes |

### Evidence Labeling
* **`VERIFIED`**: Directly confirmed from repository/API responses or inspected file contents.
* **`AI HYPOTHESIS`**: Model deduction (e.g., inferred file purpose when content was not inspected, or difficulty estimate).
* **`NOT VERIFIED`**: Missing data, truncated context, or unexecuted runtime checks.

---

## Project Structure

```text
issue-to-pr-guide/
├── app.py                   # Streamlit UI (8 structured sections, retry budget, downloads)
├── agent.py                 # Tool registry, JSON action loop, pre-checks, offline demo runner
├── diff_validator.py        # Unified diff structure validation, git apply --check, 2-attempt repair
├── local_validator.py       # Explicit-approval local test runner (temp clone, allowlist, cleanup)
├── report_builder.py        # 11-section downloadable Markdown contribution report
├── demo_fixture.py          # Sanitized offline fixture for pallets/flask#4989
├── github_utils.py          # HTTPS URL validation, ETag caching, tree & file utilities
├── llm.py                   # Google GenAI SDK wrapper & untrusted prompt boundary helpers
├── eval/
│   ├── evaluate.py          # Offline deterministic evaluation script (5 pinned issues)
│   └── fixtures/issues.json # Pinned public issue evaluation fixtures
├── scripts/
│   └── smoke_test_gemma.py  # Optional manual live API check (not run in pytest)
└── tests/
    ├── conftest.py
    ├── test_agent.py
    ├── test_app.py
    ├── test_github.py
    ├── test_llm.py
    └── test_security_and_phases.py
```

---

## Local Setup & Environment Variables

### 1. Install Dependencies
```bash
cd issue-to-pr-guide
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Credentials
Secrets are read **only** from `st.secrets` or environment variables (`.env` locally).

```dotenv
# Required for live AI analysis (not required for Offline Demo mode)
GEMMA_API_KEY=your_gemma_api_key_here

# Optional: Gemma model identifier (defaults to gemma-2-9b-it)
GEMMA_MODEL=gemma-2-9b-it

# Optional explicit fallback model (same Google GenAI provider; disabled by default)
# GEMMA_FALLBACK_MODEL=gemma-2-27b-it

# Optional: GitHub Personal Access Token (increases API rate limit from 60 to 5,000 req/hr)
GITHUB_TOKEN=
```

### 3. Run the App
```bash
streamlit run app.py
```

---

## Offline Demo Mode

No API key or Wi-Fi is required to explore the complete workflow:
1. Launch `streamlit run app.py`.
2. Click **⚡ Offline Demo**.
3. The app loads the sanitized fixture for `pallets/flask#4989` (`demo_fixture.py`) with zero network calls and zero LLM calls.
4. Fixture provenance is explicitly labeled, patch applicability is checked locally via `git apply --check`, and runtime test results remain honestly marked **`NOT RUN`**.

---

## Example End-to-End Workflow

1. **Issue Input**: Paste `https://github.com/pallets/flask/issues/4989` and click **Generate Guide** (or use **⚡ Offline Demo**).
2. **Issue Analysis**: Inspect pre-check alerts (open/closed, assignees, claiming comments, related PRs, missing `CONTRIBUTING.md`, >12 months inactivity), difficulty rating, and evidence breakdown.
3. **Repository Context**: Review repository language, stars, license, default branch, and any context truncation warnings.
4. **Agent Plan & Files to Investigate**: Review numbered steps and verified file paths (distinguishing tree existence from inspected content).
5. **Proposed Changes**: Review the unified diff and its `git apply --check` exit status and scope.
6. **Test Results**: Optionally approve an allowlisted test command in local mode (or see `NOT RUN` when skipped or on Cloud).
7. **Final Report**: Download the 11-section `contribution-report-*.md` file and use the text-only suggested Git commands and beginner checklist.

---

## Cloud vs. Local Execution Feature Table

| Capability | Streamlit Community Cloud | Local Execution |
| :--- | :---: | :---: |
| Issue URL analysis & pre-checks | Yes | Yes |
| Offline Demo mode | Yes | Yes |
| Agent loop & evidence-labeled plan | Yes | Yes |
| Unified diff generation & `git apply --check` | Yes (shallow temp clone) | Yes (shallow temp clone) |
| Approved local test execution (`local_validator.py`) | **Disabled** (detected & blocked) | **Yes** (with explicit checkbox approval) |
| Downloadable 11-section Markdown report | Yes | Yes |

---

## Security Limitations & Approval Boundaries

* **URL & Path Enforcement**: Only `https://github.com/.../issues/<id>` URLs (no credentials, non-443 ports, or lookalike hosts) are accepted. File paths and patch targets reject `../` traversal, absolute paths, null bytes, binary patches, `.git/`, `.github/workflows/`, and `.env*`.
* **Untrusted Data Isolation**: Issue bodies, comments, READMEs, and repository files are wrapped in sanitized `<untrusted_*>` delimiters and treated strictly as data.
* **Tool Permission Enforcement**: Enforced in Python (`Permission.READ_ONLY` vs `Permission.NEEDS_APPROVAL`); the model cannot run shell commands or modify its own budget or permissions.
* **Secret Redaction**: Tokens (`ghp_`, `github_pat_`, `AIza...`, `Bearer ...`) are redacted from logs, UI errors, test outputs, and downloaded reports.
* **Local Test Isolation Limits**: `local_validator.py` runs only static allowlisted commands (`shell=False`) inside a fresh temporary clone with API keys/tokens stripped from the subprocess environment and guaranteed `finally` cleanup. **Network access is NOT kernel-isolated** on standard local OS environments; test code could still attempt outbound network connections unless run in an OS/container sandbox.
* **No Automatic Git Writes**: Never installs packages automatically, commits, pushes branches, or opens pull requests.

---

## Testing & Evaluation Commands

All automated tests mock GitHub and GenAI API calls and run offline:

```bash
# Run full automated test suite
pytest tests -v

# Run deterministic 5-issue offline evaluation
python eval/evaluate.py
```
