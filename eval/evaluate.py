"""Deterministic offline evaluation script for 5 documented public GitHub issues.

Checks:
1. Issue URL parsing validity.
2. Agent JSON action schema validity.
3. Suggested file-path existence against captured repository trees.
4. Unified diff structure and applicability (``git apply --check``) against pinned file snapshots.

Runs completely offline with zero live GitHub or LLM API dependency.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agent
import diff_validator
import github_utils

DEFAULT_FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "issues.json"


def run_evaluation(fixtures_path: Path = DEFAULT_FIXTURES_PATH) -> dict:
    """Evaluate all pinned issue fixtures and return a structured summary."""
    payload = json.loads(fixtures_path.read_text(encoding="utf-8"))
    cases = payload.get("cases", [])
    registry = agent.build_tool_registry()

    results = []
    passed_count = 0

    for case in cases:
        case_id = case["id"]
        checks = {
            "url_valid": False,
            "json_valid": False,
            "paths_verified": False,
            "diff_applicable": False,
        }
        errors: list[str] = []

        # 1. URL validation
        try:
            owner, repo, num = github_utils.parse_issue_url(case["issue_url"])
            checks["url_valid"] = (
                owner == case["owner"] and repo == case["repo"] and num == case["issue_number"]
            )
        except Exception as exc:
            errors.append(f"URL parse failed: {exc}")

        # 2. JSON action validation
        try:
            raw_json = json.dumps(case["expected_json_output"])
            parsed_action = agent.parse_agent_action(raw_json)
            valid_action, val_err = agent.validate_action(parsed_action, registry)
            checks["json_valid"] = valid_action
            if not valid_action:
                errors.append(f"Action validation failed: {val_err}")
        except Exception as exc:
            errors.append(f"JSON action parse failed: {exc}")

        # 3. Path existence verification against captured repo tree
        report = case["expected_json_output"].get("args", {}).get("report", {})
        suggested = report.get("likely_files", [])
        verified = github_utils.filter_valid_files(suggested, case["repo_files"])
        checks["paths_verified"] = len(verified) == len(suggested) and len(verified) > 0
        if not checks["paths_verified"]:
            errors.append("Not all suggested paths matched captured repository tree.")

        # 4. Diff applicability via git apply --check on pinned snapshot
        diff_res = diff_validator.validate_diff_against_snapshots(
            case["proposed_diff"],
            file_snapshots=case["file_snapshots"],
            repo_files=case["repo_files"],
        )
        checks["diff_applicable"] = diff_res.applies_cleanly
        if not diff_res.applies_cleanly:
            errors.append(f"Diff check failed ({diff_res.status}): {diff_res.output}")

        all_ok = all(checks.values())
        if all_ok:
            passed_count += 1
        results.append(
            {
                "id": case_id,
                "passed": all_ok,
                "checks": checks,
                "errors": errors,
            }
        )

    return {
        "total_cases": len(cases),
        "passed_cases": passed_count,
        "results": results,
    }


def main() -> int:
    """CLI entry point for offline deterministic evaluation."""
    summary = run_evaluation()
    print(f"Evaluated {summary['passed_cases']}/{summary['total_cases']} pinned issue cases:")
    for item in summary["results"]:
        status = "PASS" if item["passed"] else "FAIL"
        print(f"  [{status}] {item['id']}: {item['checks']}")
        for err in item["errors"]:
            print(f"      error: {err}")
    return 0 if summary["passed_cases"] == summary["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
