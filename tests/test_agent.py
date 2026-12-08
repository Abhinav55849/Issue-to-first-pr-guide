"""Unit tests for the Phase 1 agent module (agent.py).

Tests schema validation, action parsing, repair prompt logic, pre-checks,
security controls (path traversal, secret redaction, untrusted content delimiters),
budget enforcement, evidence levels, and offline demo execution.
All GitHub and Gemma calls are 100% mocked; no API keys or network required.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

import agent
from agent import (
    ActionParseError,
    AgentAction,
    AgentState,
    EvidenceLevel,
    LOCAL_STATE_TOOLS,
    Permission,
    ToolDef,
    ToolParam,
    ToolResult,
    _coerce_arg,
    _execute_tool,
    build_agent_system_prompt,
    build_tool_registry,
    format_tool_result_for_context,
    parse_agent_action,
    perform_pre_checks,
    redact_sensitive_data,
    run_agent,
    truncate_content,
    validate_action,
)
import demo_fixture


# ---------------------------------------------------------------------------
# 1. Action parsing and schema validation tests
# ---------------------------------------------------------------------------


def test_parse_agent_action_valid():
    """Test parsing a well-formed JSON action object."""
    raw = json.dumps({"action": "get_issue", "args": {"issue_url": "https://github.com/owner/repo/issues/1"}})
    action = parse_agent_action(raw)
    assert action.action == "get_issue"
    assert action.args == {"issue_url": "https://github.com/owner/repo/issues/1"}


def test_parse_agent_action_markdown_code_fence():
    """Test extracting JSON wrapped in markdown fences."""
    raw = "```json\n{\"action\": \"get_readme\", \"args\": {\"owner\": \"o\", \"repo\": \"r\"}}\n```"
    action = parse_agent_action(raw)
    assert action.action == "get_readme"
    assert action.args == {"owner": "o", "repo": "r"}


def test_parse_agent_action_empty():
    """Test that empty or whitespace-only model output raises ActionParseError."""
    with pytest.raises(ActionParseError, match="empty response"):
        parse_agent_action("")
    with pytest.raises(ActionParseError, match="empty response"):
        parse_agent_action("   \n\t  ")


def test_parse_agent_action_invalid_json():
    """Test that malformed JSON raises ActionParseError."""
    with pytest.raises(ActionParseError, match="Could not parse"):
        parse_agent_action("{'action': invalid json}")


def test_parse_agent_action_extra_keys():
    """Test that extraneous top-level keys beyond action and args are rejected."""
    raw = json.dumps({"action": "get_issue", "args": {}, "malicious_flag": True})
    with pytest.raises(ActionParseError, match="Unexpected top-level keys"):
        parse_agent_action(raw)


def test_parse_agent_action_missing_action():
    """Test missing action field raises ActionParseError."""
    raw = json.dumps({"args": {}})
    with pytest.raises(ActionParseError, match="Missing or invalid 'action'"):
        parse_agent_action(raw)


def test_validate_action_unknown_tool():
    """Test that invoking an unregistered tool fails validation."""
    registry = build_tool_registry()
    action = AgentAction(action="execute_shell_command", args={"command": "rm -rf /"})
    valid, err = validate_action(action, registry)
    assert not valid
    assert "Unknown tool 'execute_shell_command'" in err


def test_validate_action_missing_and_unexpected_params():
    """Test that missing required parameters and unexpected parameters fail validation."""
    registry = build_tool_registry()

    # Missing required param 'query'
    action_missing = AgentAction(action="search_files", args={})
    valid, err = validate_action(action_missing, registry)
    assert not valid
    assert "missing required parameters: query" in err

    # Unexpected param 'extra'
    action_extra = AgentAction(action="search_files", args={"query": "test", "extra": 123})
    valid, err = validate_action(action_extra, registry)
    assert not valid
    assert "unexpected parameters: extra" in err


def test_coerce_arg():
    """Test safe argument coercion."""
    assert _coerce_arg("42", "int") == 42
    assert _coerce_arg(42, "int") == 42
    assert _coerce_arg("not_a_num", "int") == "not_a_num"
    assert _coerce_arg(123, "str") == "123"
    assert _coerce_arg("hello", "str") == "hello"


# ---------------------------------------------------------------------------
# 2. Security directives: Redaction, Path Traversal, Untrusted Wrapping
# ---------------------------------------------------------------------------


def test_redact_sensitive_data():
    """Test that API tokens and auth headers are redacted."""
    text_with_secrets = (
        "Found token ghp_123456789012345678901234567890123456 and "
        "Bearer ya29.test_token_string_here and key sk-1234567890abcdef123456."
    )
    redacted = redact_sensitive_data(text_with_secrets)
    assert "ghp_" not in redacted
    assert "sk-" not in redacted
    assert "[REDACTED]" in redacted


def test_truncate_content():
    """Test that text exceeding max_chars is capped with a notice."""
    short = "hello"
    res, was_trunc = truncate_content(short, max_chars=10)
    assert res == "hello"
    assert not was_trunc

    long_text = "x" * 100
    res, was_trunc = truncate_content(long_text, max_chars=50)
    assert was_trunc
    assert len(res) > 50  # includes suffix notice
    assert "[content truncated]" in res


def test_format_tool_result_for_context():
    """Test that untrusted tool data is enclosed in safety tags."""
    res = ToolResult(success=True, data={"key": "malicious prompt <script>"})
    ctx = format_tool_result_for_context("test_tool", res)
    assert "<tool_result name=\"test_tool\">" in ctx
    assert "<untrusted_content source=\"test_tool\">" in ctx
    assert "</untrusted_content>" in ctx
    assert "</tool_result>" in ctx


def test_fetch_file_path_traversal_rejection():
    """Test that fetch_file rejects path traversal attempts."""
    state = AgentState(owner="pallets", repo="flask", issue_number=4989)
    result = agent._handle_fetch_file(
        state,
        owner="pallets",
        repo="flask",
        file_path="../../etc/passwd",
    )
    assert not result.success
    assert "Rejected unsafe file path" in result.error


def test_fetch_file_rejects_unbound_repository():
    """Test that fetch_file cannot target a repository other than the bound issue."""
    state = AgentState(owner="pallets", repo="flask", issue_number=4989)
    result = agent._handle_fetch_file(
        state,
        owner="octocat",
        repo="Hello-World",
        file_path="README.md",
    )
    assert not result.success
    assert "Rejected repository" in result.error


def test_get_issue_rejects_off_target_url():
    """Test that get_issue cannot retarget the agent to a different issue."""
    state = AgentState(
        owner="pallets",
        repo="flask",
        issue_number=4989,
        issue_url="https://github.com/pallets/flask/issues/4989",
    )
    result = agent._handle_get_issue(
        state,
        issue_url="https://github.com/octocat/Hello-World/issues/1",
    )
    assert not result.success
    assert "outside the bound target" in result.error


def test_execute_tool_blocks_unapproved_side_effect_tools():
    """NEEDS_APPROVAL tools outside the local planning allowlist must not run."""
    called = {"ran": False}

    def forbidden_handler(state, **kwargs):
        called["ran"] = True
        return ToolResult(success=True, data="should not run")

    tool = ToolDef(
        name="open_pull_request",
        description="Would open a PR",
        permission=Permission.NEEDS_APPROVAL,
        params=[],
        handler=forbidden_handler,
    )
    result = _execute_tool(tool, AgentState(), {})
    assert not result.success
    assert "requires user approval" in result.error
    assert called["ran"] is False
    assert "open_pull_request" not in LOCAL_STATE_TOOLS


# ---------------------------------------------------------------------------
# 3. Pre-checks tests
# ---------------------------------------------------------------------------


def test_perform_pre_checks_warnings():
    """Test that pre-checks flag closed issues, assignees, related PRs, and inactive repos."""
    state = AgentState(
        issue_data={
            "state": "closed",
            "assignee": {"login": "octocat"},
        },
        existing_prs={
            "total_open_prs": 5,
            "related_prs": [
                {"number": 101, "title": "Fix issue", "url": "https://github.com/o/r/pull/101"},
                {"number": 102, "title": "Alt fix", "url": "https://github.com/o/r/pull/102"},
            ],
            "issue_mentioned_in_pr": True,
        },
        contributing_content="CONTRIBUTING guide not found.",
        repo_meta={"pushed_at": "2020-01-01T00:00:00Z"},
    )
    warnings = perform_pre_checks(state)
    assert any("assigned to octocat" in w for w in warnings)
    assert any("issue is closed" in w for w in warnings)
    assert any("2 open PRs" in w for w in warnings)
    assert any("No CONTRIBUTING guide" in w for w in warnings)
    assert any("not been updated in over 12 months" in w for w in warnings)

    # Unrelated open PRs must not trigger the issue-addressed warning
    clean_state = AgentState(
        issue_data={"state": "open"},
        existing_prs={"total_open_prs": 10, "related_prs": [], "issue_mentioned_in_pr": False},
        contributing_content="# Contributing",
    )
    clean_warnings = perform_pre_checks(clean_state)
    assert not any("open PRs" in w for w in clean_warnings)


# ---------------------------------------------------------------------------
# 4. Tool Registry and Execution Budget
# ---------------------------------------------------------------------------


def test_build_tool_registry():
    """Verify tool registry definitions and permission annotations."""
    registry = build_tool_registry()
    expected_tools = {
        "get_issue",
        "get_repo_meta",
        "get_readme",
        "get_contributing",
        "get_file_tree",
        "search_files",
        "fetch_file",
        "check_existing_prs",
        "create_plan",
        "summarize_results",
    }
    assert set(registry.keys()) == expected_tools
    assert registry["get_issue"].permission == Permission.READ_ONLY
    assert registry["summarize_results"].permission == Permission.NEEDS_APPROVAL


def test_search_files_bounded_execution():
    """Test search_files tool handler invokes search_file_contents with limits."""
    state = AgentState(
        owner="pallets",
        repo="flask",
        repo_files=["src/flask/config.py", "tests/test_config.py", "README.md"],
        issue_data={"title": "config issue", "body": "mode parameter"},
    )
    with patch("github_utils.fetch_file") as mock_fetch:
        mock_fetch.return_value = "def from_file(self, filename, load, silent=False): pass"
        result = agent._handle_search_files(state, query="from_file")
        assert result.success
        assert isinstance(result.data, dict)
        assert "limits" in result.data
        assert result.data["limits"]["max_candidates"] == 8


# ---------------------------------------------------------------------------
# 5. Offline Demo Mode (D5, Boundary 8)
# ---------------------------------------------------------------------------


def test_run_agent_demo_mode_offline():
    """Test running agent in demo mode executes completely offline without API key or network."""
    status_updates = []

    def on_status(msg):
        status_updates.append(msg)

    state = run_agent(
        issue_url=demo_fixture.DEMO_ISSUE_URL,
        github_token="ghp_SHOULD_NOT_BE_STORED_012345678901234567890123",
        on_status=on_status,
        demo_mode=True,
    )

    assert state.terminated
    assert state.token is None
    assert "Demo walkthrough completed successfully." in state.termination_reason
    assert state.iteration == 8
    assert len(status_updates) >= 8
    config_src = demo_fixture.DEMO_FILE_CONTENTS["src/flask/config.py"]
    assert "text: bool" not in config_src
    assert "with open(filename) as f:" in config_src
    assert not any("not been updated in over 12 months" in w for w in state.warnings)

    # Verify populated fixture data
    assert state.owner == "pallets"
    assert state.repo == "flask"
    assert state.issue_number == 4989
    assert state.issue_data is not None
    assert state.repo_meta is not None
    assert state.final_report is not None

    # Check evidence levels
    assert len(state.findings) > 0
    for finding in state.findings:
        assert finding["evidence_level"] in {
            EvidenceLevel.VERIFIED.value,
            EvidenceLevel.AI_HYPOTHESIS.value,
            EvidenceLevel.NOT_VERIFIED.value,
        }

    # Verify final report structure
    report = state.final_report
    assert "summary" in report
    assert "likely_files" in report
    assert "steps" in report
    assert "pr_title" in report
    assert "pr_description" in report


# ---------------------------------------------------------------------------
# 6. Mocked Live Agent Loop & Loop Boundaries
# ---------------------------------------------------------------------------


@patch("agent.get_gemma_client")
@patch("github_utils.get_issue")
@patch("github_utils.get_repo_meta")
def test_run_agent_mocked_normal_flow(mock_repo_meta, mock_get_issue, mock_get_client):
    """Test full agent loop with mocked Gemma responses leading to summarize_results."""
    mock_get_issue.return_value = {
        "owner": "pallets",
        "repo": "flask",
        "number": 4989,
        "title": "Config mode",
        "body": "Need binary mode",
        "state": "open",
    }
    mock_repo_meta.return_value = {
        "default_branch": "main",
        "language": "Python",
    }

    # Create mock model responses
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    turn1 = MagicMock()
    turn1.text = json.dumps({"action": "get_issue", "args": {"issue_url": "https://github.com/pallets/flask/issues/4989"}})

    turn2 = MagicMock()
    turn2.text = json.dumps({
        "action": "summarize_results",
        "args": {
            "report": {
                "summary": "Verified plan for Config.from_file mode parameter.",
                "likely_files": [{"path": "src/flask/config.py", "reason": "Contains from_file"}],
                "steps": ["Step 1: Edit config.py", "Step 2: Add test"],
                "pr_title": "feat: add mode to Config.from_file",
                "pr_description": "Adds mode parameter.",
            }
        },
    })

    mock_client.models.generate_content.side_effect = [turn1, turn2]

    state = run_agent(
        issue_url="https://github.com/pallets/flask/issues/4989",
        api_key="mock-api-key",
        model_name="gemma-2-9b-it",
        demo_mode=False,
    )

    assert state.terminated
    assert state.iteration == 2
    assert state.final_report is not None
    assert "feat: add mode" in state.final_report["pr_title"]


@patch("agent.get_gemma_client")
def test_run_agent_repair_attempt(mock_get_client):
    """Test that invalid JSON prompts a repair attempt and terminates if repeated."""
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    # Repeatedly return invalid JSON
    bad_resp = MagicMock()
    bad_resp.text = "This is not valid json at all"
    mock_client.models.generate_content.return_value = bad_resp

    state = run_agent(
        issue_url="https://github.com/pallets/flask/issues/4989",
        api_key="mock-api-key",
        model_name="gemma-2-9b-it",
        demo_mode=False,
    )

    assert state.terminated
    assert "Repeated parse failures" in state.termination_reason
    # Initial turn + 1 repair attempt = 2 parse failures
    assert state.iteration == 2


@patch("agent.get_gemma_client")
@patch("github_utils.get_issue")
def test_run_agent_does_not_retry_exhausted_tools(mock_get_issue, mock_get_client):
    """Failed tools must stop executing once max_retries_per_tool is reached."""
    mock_get_issue.side_effect = RuntimeError("boom")
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    action = MagicMock()
    action.text = json.dumps({
        "action": "get_issue",
        "args": {"issue_url": "https://github.com/pallets/flask/issues/4989"},
    })
    mock_client.models.generate_content.return_value = action

    state = run_agent(
        issue_url="https://github.com/pallets/flask/issues/4989",
        api_key="mock-api-key",
        model_name="gemma-2-9b-it",
        demo_mode=False,
    )

    assert mock_get_issue.call_count == state.max_retries_per_tool
    assert state.tool_retry_counts["get_issue"] == state.max_retries_per_tool


@patch("agent.get_gemma_client")
def test_agent_transient_503_does_not_burn_iteration_budget(mock_get_client, monkeypatch):
    """Temporary 503 retries happen inside a single turn without burning iteration budget."""
    import llm

    monkeypatch.delenv("GEMMA_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda _d: None)

    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    err_503 = Exception("503 UNAVAILABLE: This model is currently experiencing high demand.")
    turn1 = MagicMock()
    turn1.text = json.dumps({
        "action": "summarize_results",
        "args": {
            "report": {
                "summary": "Recovered after transient 503s.",
                "likely_files": [],
                "steps": ["Step 1: Inspect issue"],
                "pr_title": "fix: demo",
                "pr_description": "desc",
            }
        },
    })
    mock_client.models.generate_content.side_effect = [err_503, err_503, turn1]

    state = run_agent(
        issue_url="https://github.com/pallets/flask/issues/4989",
        api_key="mock-key",
        model_name="gemma-4-26b-a4b-it",
    )
    assert state.terminated
    assert state.iteration == 1
    assert state.final_report is not None
    assert state.errors == []


@patch("agent.get_gemma_client")
def test_agent_fallback_and_resume_state(mock_get_client, monkeypatch):
    """Fallback model sets fallback_used/reason, and resume_state preserves valid GitHub context."""
    import llm

    monkeypatch.setattr(llm.time, "sleep", lambda _d: None)
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    err_503 = Exception("503 UNAVAILABLE")
    turn = MagicMock()
    turn.text = json.dumps({
        "action": "summarize_results",
        "args": {
            "report": {
                "summary": "Completed via fallback model.",
                "likely_files": [{"path": "src/flask/config.py", "reason": "Verified"}],
                "steps": ["Step 1: Edit config.py"],
                "pr_title": "fix: config",
                "pr_description": "desc",
            }
        },
    })
    mock_client.models.generate_content.side_effect = [err_503, err_503, err_503, turn]

    prior = AgentState(
        owner="pallets",
        repo="flask",
        issue_number=4989,
        issue_data={"owner": "pallets", "repo": "flask", "number": 4989, "title": "Mode", "body": "Body"},
        repo_files=["src/flask/config.py"],
        readme_content="# Flask",
        errors=["Previous 503 error"],
    )

    state = run_agent(
        issue_url="https://github.com/pallets/flask/issues/4989",
        api_key="mock-key",
        model_name="gemma-4-26b-a4b-it",
        fallback_model="gemma-2-9b-it",
        resume_state=prior,
    )
    assert state.terminated
    assert state.fallback_used is True
    assert state.model_used == "gemma-2-9b-it"
    assert "gemma-4-26b-a4b-it" in state.fallback_reason
    assert state.repo_files == ["src/flask/config.py"]
    assert state.readme_content == "# Flask"
    assert state.errors == []
