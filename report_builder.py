"""Phase 4 — Structured 11-section Markdown contribution report builder.

Produces an honest, auditable, downloadable Markdown report from an
``AgentState`` (plus optional Phase 2 patch validation and Phase 3 local
test results). Never executes Git commands and never fabricates test results.
"""

from __future__ import annotations

import re
from typing import Any

import github_utils


def _slugify_branch(title: str, issue_number: int) -> str:
    """Create a safe git branch name suggestion from the issue number and title."""
    slug = re.sub(r"[^a-z0-9]+", "-", (title or "fix").lower()).strip("-")
    slug = slug[:36].strip("-") or "issue-fix"
    return f"fix/issue-{issue_number}-{slug}"


def build_contribution_report_data(
    state: Any,
    verified_files: list[dict[str, Any]] | None = None,
    patch_validation: Any | None = None,
    local_test_result: Any | None = None,
) -> dict[str, Any]:
    """Assemble structured data for all 11 required contribution report sections."""
    issue = state.issue_data or {}
    report = state.final_report or {}
    plan = state.plan or {}

    owner = state.owner or issue.get("owner", "owner")
    repo = state.repo or issue.get("repo", "repo")
    number = state.issue_number or issue.get("number", 0)
    branch = state.default_branch or "main"
    title = issue.get("title", f"Issue #{number}")

    # 1. Issue summary & objective
    issue_summary = str(
        report.get("summary") or plan.get("summary") or "No summary generated."
    ).strip()

    # 2. Verified facts, AI hypotheses, unknowns
    verified_facts: list[str] = []
    ai_hypotheses: list[str] = []
    unknowns: list[str] = []

    for f in state.findings or []:
        ev = str(f.get("evidence_level", "")).upper()
        fact = str(f.get("fact", "")).strip()
        src = str(f.get("source", "")).strip()
        line = f"{fact} (source: {src})" if src else fact
        if ev == "VERIFIED":
            verified_facts.append(line)
        elif ev == "NOT VERIFIED":
            unknowns.append(line)
        else:
            ai_hypotheses.append(line)

    evidence_map = report.get("evidence_labels") or plan.get("evidence_labels") or {}
    if isinstance(evidence_map, dict):
        for key, label in evidence_map.items():
            upper = str(label).upper()
            entry = f"{key}: {upper}"
            if upper == "VERIFIED" and entry not in verified_facts:
                verified_facts.append(entry)
            elif upper == "NOT VERIFIED" and entry not in unknowns:
                unknowns.append(entry)
            elif upper == "AI HYPOTHESIS" and entry not in ai_hypotheses:
                ai_hypotheses.append(entry)

    for omitted in getattr(state, "omitted_context", []) or []:
        if omitted not in unknowns:
            unknowns.append(f"Omitted/truncated context: {omitted}")

    if not state.fetched_files:
        unknowns.append("Source file contents were not deeply inspected; file purposes remain AI hypotheses.")

    # 3. Repository files inspected & why they matter
    files_inspected: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    for item in verified_files or report.get("likely_files") or []:
        if isinstance(item, dict) and item.get("path"):
            p = str(item["path"])
            seen_paths.add(p)
            files_inspected.append(
                {
                    "path": p,
                    "reason": str(item.get("reason", "Identified as relevant.")),
                    "inspected_content": "Yes" if p in (state.fetched_files or {}) else "Tree path only",
                }
            )
    for p in (state.fetched_files or {}).keys():
        if p not in seen_paths:
            files_inspected.append(
                {
                    "path": p,
                    "reason": "Fetched directly by agent for inspection.",
                    "inspected_content": "Yes",
                }
            )

    # 4. Implementation plan
    difficulty = str(plan.get("difficulty") or report.get("difficulty") or "medium").lower()
    if difficulty not in ("easy", "medium", "hard"):
        difficulty = "medium"
    difficulty_reasons = plan.get("difficulty_reasons") or report.get("difficulty_reasons") or []
    uncertainty_note = str(
        plan.get("uncertainty_note")
        or report.get("uncertainty_note")
        or "Difficulty and implementation scope are AI estimates until validated against local code and tests."
    )
    steps = plan.get("implementation_steps") or report.get("steps") or []

    # 5. Proposed unified diff & 6. Patch validation status
    proposed_diff = (getattr(state, "proposed_diff", "") or report.get("proposed_diff") or "").strip()
    pv = patch_validation or getattr(state, "patch_validation", None)
    if pv is None:
        patch_status = {
            "status": "NOT_VALIDATED",
            "exit_code": None,
            "output": "Patch validation was not run.",
            "disclaimer": "No diff was validated against git apply --check.",
        }
    elif isinstance(pv, dict):
        patch_status = pv
    else:
        patch_status = {
            "status": pv.status,
            "exit_code": pv.exit_code,
            "output": pv.output,
            "affected_files": pv.affected_files,
            "validation_scope": pv.validation_scope,
            "attempts": pv.attempts,
            "disclaimer": pv.disclaimer,
        }

    # 7. Actual test results (or explicitly NOT RUN)
    tr = local_test_result or getattr(state, "local_test_result", None)
    if tr is None:
        test_results = {
            "status": "NOT RUN",
            "command": "",
            "exit_code": None,
            "output": "Local test execution has NOT RUN.",
            "network_disclosure": "No local commands were executed.",
        }
    elif isinstance(tr, dict):
        test_results = tr
    else:
        test_results = {
            "status": tr.status,
            "command": tr.command,
            "exit_code": tr.exit_code,
            "output": tr.output,
            "pinned_revision": tr.pinned_revision,
            "network_isolated": tr.network_isolated,
            "network_disclosure": tr.network_disclosure,
        }

    # 8. Known limitations & remaining work
    limitations: list[str] = list(state.warnings or [])
    if getattr(state, "omitted_context", None):
        limitations.extend(state.omitted_context)
    if test_results.get("status") in ("NOT RUN", "APPROVAL_REQUIRED", "BLOCKED_CLOUD"):
        limitations.append("Automated project tests have NOT RUN against the proposed change.")
    if patch_status.get("status") != "APPLIES_CLEANLY":
        limitations.append("Proposed diff has not been confirmed to apply cleanly to the base revision.")
    if not limitations:
        limitations.append("Review the diff carefully and run the full project test suite locally before opening a PR.")

    # 9. Suggested Git commands (text only — never auto-executed)
    topic_branch = _slugify_branch(title, number)
    git_commands = [
        f"git clone https://github.com/<your-username>/{repo}.git",
        f"cd {repo}",
        f"git remote add upstream https://github.com/{owner}/{repo}.git",
        f"git fetch upstream && git checkout -b {topic_branch} upstream/{branch}",
        "# Apply or implement changes carefully and run the project's test suite",
        "git status",
        f'git add <modified-files> && git commit -m "fix: address #{number}"',
        f"git push -u origin {topic_branch}",
    ]

    # 10. Suggested PR title & description
    pr_title = str(report.get("pr_title") or f"fix: address issue #{number}").strip()
    pr_description = str(
        report.get("pr_description")
        or f"## Summary\nAddresses #{number}.\n\n## Verification\n- Local tests: {test_results.get('status', 'NOT RUN')}"
    ).strip()

    # 11. Beginner checklist
    beginner_checklist = [
        "Read CONTRIBUTING.md and the project's Code of Conduct.",
        "Check for an existing open PR or issue assignment before starting.",
        "Follow the project's issue-claiming process (e.g., comment if required by maintainers).",
        "Review every line of the proposed diff carefully for edge cases and style.",
        "Run the project's required test suite and linters locally.",
        "Follow the repository's commit message and Pull Request conventions.",
    ]

    return {
        "owner": owner,
        "repo": repo,
        "number": number,
        "title": title,
        "issue_url": state.issue_url or issue.get("html_url", ""),
        "issue_summary": issue_summary,
        "verified_facts": verified_facts,
        "ai_hypotheses": ai_hypotheses,
        "unknowns": unknowns,
        "files_inspected": files_inspected,
        "difficulty": difficulty,
        "difficulty_reasons": difficulty_reasons,
        "uncertainty_note": uncertainty_note,
        "steps": steps,
        "proposed_diff": proposed_diff,
        "patch_validation": patch_status,
        "test_results": test_results,
        "limitations": limitations,
        "git_commands": git_commands,
        "pr_title": pr_title,
        "pr_description": pr_description,
        "beginner_checklist": beginner_checklist,
    }


def render_markdown_report(
    state: Any,
    verified_files: list[dict[str, Any]] | None = None,
    patch_validation: Any | None = None,
    local_test_result: Any | None = None,
) -> str:
    """Render the complete 11-section downloadable Markdown contribution report."""
    data = build_contribution_report_data(
        state=state,
        verified_files=verified_files,
        patch_validation=patch_validation,
        local_test_result=local_test_result,
    )

    lines: list[str] = [
        f"# Contribution Report: {data['owner']}/{data['repo']}#{data['number']}",
        "",
        f"**Issue:** {data['title']}  ",
        f"**URL:** {data['issue_url']}",
        "",
        "## 1. Issue Summary and Objective",
        data["issue_summary"],
        "",
        "## 2. Verified Facts, AI Hypotheses, and Unknowns",
        "### VERIFIED Facts",
    ]
    if data["verified_facts"]:
        lines.extend(f"- {item}" for item in data["verified_facts"])
    else:
        lines.append("- None recorded.")

    lines.extend(["", "### AI HYPOTHESIS"])
    if data["ai_hypotheses"]:
        lines.extend(f"- {item}" for item in data["ai_hypotheses"])
    else:
        lines.append("- None recorded.")

    lines.extend(["", "### NOT VERIFIED / Unknowns"])
    if data["unknowns"]:
        lines.extend(f"- {item}" for item in data["unknowns"])
    else:
        lines.append("- None recorded.")

    lines.extend(["", "## 3. Repository Files Inspected and Why They Matter"])
    if data["files_inspected"]:
        for item in data["files_inspected"]:
            lines.append(
                f"- `{item['path']}` *(Content inspected: {item['inspected_content']})*: {item['reason']}"
            )
    else:
        lines.append("- No repository files were conclusively verified.")

    lines.extend([
        "",
        "## 4. Implementation Plan",
        f"- **Estimated Difficulty:** `{data['difficulty']}`",
        f"- **Uncertainty Note:** {data['uncertainty_note']}",
    ])
    if data["difficulty_reasons"]:
        lines.append("- **Evidence-based Reasons:**")
        lines.extend(f"  - {r}" for r in data["difficulty_reasons"])
    if data["steps"]:
        lines.append("")
        for idx, step in enumerate(data["steps"], 1):
            lines.append(f"{idx}. {step}")

    lines.extend(["", "## 5. Proposed Unified Diff"])
    if data["proposed_diff"]:
        lines.extend(["```diff", data["proposed_diff"], "```"])
    else:
        lines.append("No unified diff was generated.")

    pv = data["patch_validation"]
    lines.extend([
        "",
        "## 6. Patch Validation Status",
        f"- **Status:** `{pv.get('status', 'NOT_VALIDATED')}`",
        f"- **Exit Code:** `{pv.get('exit_code')}`",
        f"- **Scope:** {pv.get('validation_scope', 'none')}",
        f"- **Note:** {pv.get('disclaimer', '')}",
        "```text",
        str(pv.get("output", "")),
        "```",
    ])

    tr = data["test_results"]
    lines.extend([
        "",
        "## 7. Actual Test Results",
        f"- **Status:** `{tr.get('status', 'NOT RUN')}`",
    ])
    if tr.get("command"):
        lines.append(f"- **Command:** `{tr['command']}` (exit code: `{tr.get('exit_code')}`)")
    if tr.get("pinned_revision"):
        lines.append(f"- **Pinned Revision:** `{tr['pinned_revision']}`")
    if tr.get("network_disclosure"):
        lines.append(f"- **Isolation Note:** {tr['network_disclosure']}")
    if tr.get("output"):
        lines.extend(["```text", str(tr["output"]), "```"])

    lines.extend(["", "## 8. Known Limitations and Remaining Work"])
    lines.extend(f"- {item}" for item in data["limitations"])

    lines.extend([
        "",
        "## 9. Suggested Git Commands (Text Only — Not Executed)",
        "```bash",
        *data["git_commands"],
        "```",
    ])

    lines.extend([
        "",
        "## 10. Suggested PR Title and Description",
        f"**Title:** `{data['pr_title']}`",
        "",
        "```markdown",
        data["pr_description"],
        "```",
    ])

    lines.extend(["", "## 11. Beginner Checklist"])
    lines.extend(f"- [ ] {item}" for item in data["beginner_checklist"])

    raw_md = "\n".join(lines).strip() + "\n"
    return github_utils.redact_secrets(raw_md)
