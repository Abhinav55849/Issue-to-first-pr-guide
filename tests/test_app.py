"""Unit tests for Streamlit UI helper functions and rendering logic."""

from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

import app


def test_init_session_state():
    """Test initializing default session state."""
    # Clear session state
    for k in list(st.session_state.keys()):
        del st.session_state[k]

    app.init_session_state()

    assert st.session_state.guide_data is None
    assert st.session_state.issue_meta is None
    assert st.session_state.repo_files == []
    assert st.session_state.default_branch == "main"
    assert st.session_state.verified_files == []
    assert st.session_state.url_input == ""


def test_handle_example_click():
    """Test populating example URL into session state."""
    app.handle_example_click("https://github.com/pallets/flask/issues/5000")
    assert st.session_state.url_input == "https://github.com/pallets/flask/issues/5000"


@pytest.mark.parametrize("failure", [RuntimeError("503 unavailable"), TimeoutError("request timed out")])
def test_analysis_flag_resets_after_workflow_failure(monkeypatch, failure):
    app.init_session_state()
    st.session_state.analysis_in_progress = True
    status = MagicMock()
    status_context = MagicMock()
    status_context.__enter__.return_value = status
    monkeypatch.setattr(app.st, "status", lambda *args, **kwargs: status_context)
    monkeypatch.setattr(app.agent, "run_agent", lambda **kwargs: (_ for _ in ()).throw(failure))

    app._execute_agent_workflow(
        target_issue_url="https://github.com/pallets/flask/issues/1",
        active_api_key="key",
        target_model="model",
        github_token_override=None,
        is_demo=False,
    )

    assert st.session_state.analysis_in_progress is False
    assert st.session_state.last_error


def test_new_script_execution_clears_interrupted_analysis_flag(monkeypatch):
    app.init_session_state()
    st.session_state.analysis_in_progress = True
    monkeypatch.setattr(app, "render_settings_drawer", lambda: (None, "model", None))
    monkeypatch.setattr(app, "render_header", lambda **kwargs: None)
    monkeypatch.setattr(app.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "text_input", lambda *args, **kwargs: "")
    monkeypatch.setattr(app.st, "columns", lambda *args, **kwargs: [MagicMock(), MagicMock(), MagicMock()])
    monkeypatch.setattr(app.st, "button", lambda *args, **kwargs: False)
    monkeypatch.setattr(app.st, "caption", lambda *args, **kwargs: None)

    app.main()

    assert st.session_state.analysis_in_progress is False


@patch("app.st.markdown")
def test_render_header(mock_markdown):
    """Test header rendering with configured vs unconfigured API key."""
    app.render_header(api_key_configured=True)
    assert mock_markdown.called
    html_arg = mock_markdown.call_args[0][0]
    assert "Issue-to-First-PR Guide" in html_arg
    assert "Ready" in html_arg

    app.render_header(api_key_configured=False)
    html_arg = mock_markdown.call_args[0][0]
    assert "API Key Needed" in html_arg


def test_streamlit_top_chrome_uses_dark_theme():
    assert '[data-testid="stHeader"]' in app.GITHUB_CSS
    assert '[data-testid="stToolbar"]' in app.GITHUB_CSS
    assert "background: #0D1117" in app.GITHUB_CSS
    assert "stDeployButton" not in app.GITHUB_CSS


@patch("app.st.markdown")
def test_render_issue_summary(mock_markdown):
    """Test rendering repository and issue summary card."""
    issue_meta = {
        "owner": "pallets",
        "repo": "flask",
        "number": 5000,
        "title": "Fix routing bug",
        "state": "open",
        "html_url": "https://github.com/pallets/flask/issues/5000",
        "labels": ["bug", "routing"],
    }
    app.render_issue_summary(issue_meta)
    assert mock_markdown.called
    html_arg = mock_markdown.call_args[0][0]
    assert "pallets" in html_arg
    assert "flask" in html_arg
    assert "Fix routing bug" in html_arg
    assert "#5000" in html_arg
    assert "Open" in html_arg
    assert "routing" in html_arg


@patch("app.st.markdown")
def test_render_issue_summary_escapes_html(mock_markdown):
    """Untrusted issue fields must not be injected as raw HTML."""
    issue_meta = {
        "owner": "pallets",
        "repo": "flask",
        "number": 1,
        "title": "<script>alert(1)</script>",
        "state": "open",
        "html_url": "javascript:alert(1)",
        "labels": ["<img src=x onerror=alert(1)>"],
    }
    app.render_issue_summary(issue_meta)
    html_arg = mock_markdown.call_args[0][0]
    assert "<script>" not in html_arg
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_arg
    assert "javascript:alert(1)" not in html_arg
    assert "<img src=x" not in html_arg
    assert "https://github.com/pallets/flask/issues/1" in html_arg


@patch("app.st.code")
@patch("app.st.markdown")
def test_render_guide_sections(mock_markdown, mock_code):
    """Test rendering the 4 contribution guide sections."""
    guide = {
        "summary": "This is a detailed overview of the issue for beginners.",
        "likely_files": [{"path": "src/flask/app.py", "reason": "Routing logic is here"}],
        "steps": ["Step 1: Inspect app.py", "Step 2: Add test in tests/test_app.py"],
        "pr_title": "fix(routing): resolve edge-case in route matching",
        "pr_description": "## Problem\nRouting fails.\n\n## Solution\nFix logic.",
    }
    verified_files = [
        {"path": "src/flask/app.py", "reason": "Routing logic is here"}
    ]

    app.render_guide_sections(
        guide=guide,
        verified_files=verified_files,
        owner="pallets",
        repo="flask",
        branch="main",
    )

    assert mock_markdown.called
    assert mock_code.called
    # Check that PR title and PR description were rendered in code blocks
    code_calls = [c[0][0] for c in mock_code.call_args_list]
    assert guide["pr_title"] in code_calls
    assert guide["pr_description"] in code_calls


@patch("app.st.code")
@patch("app.st.markdown")
def test_render_guide_sections_escapes_html(mock_markdown, mock_code):
    """Guide summary, warnings, reasons, and steps must be HTML-escaped."""
    guide = {
        "summary": "<script>alert('sum')</script>",
        "warnings": ["<b>bad</b>"],
        "difficulty": "<i>hard</i>",
        "likely_files": [{"path": "src/flask/app.py", "reason": "<img src=x>"}],
        "steps": ["Step 1: run <script>x</script>"],
        "pr_title": "safe title",
        "pr_description": "safe body",
    }
    app.render_guide_sections(
        guide=guide,
        verified_files=[{"path": "src/flask/app.py", "reason": "<img src=x>"}],
        owner="pallets",
        repo="flask",
        branch="main",
    )
    html_blobs = "".join(str(c[0][0]) for c in mock_markdown.call_args_list)
    assert "<script>alert('sum')</script>" not in html_blobs
    assert "&lt;script&gt;alert(&#x27;sum&#x27;)&lt;/script&gt;" in html_blobs
    assert "<b>bad</b>" not in html_blobs
    assert "&lt;b&gt;bad&lt;/b&gt;" in html_blobs
    assert "<img src=x>" not in html_blobs


def test_github_css_dark_header_and_blue_action_buttons():
    """Verify dark Streamlit top header CSS and blue styling for Offline Demo and Download buttons."""
    css = app.GITHUB_CSS
    assert 'header[data-testid="stHeader"]' in css
    assert "background-color: var(--gh-bg)" in css
    assert '[data-testid="stAppDeployButton"]' in css
    assert "div.st-key-offline_demo_btn button" in css
    assert "div.st-key-download_report_btn button" in css
    assert 'div[data-testid="stDownloadButton"] > button' in css
    assert "--gh-blue-bg: #1F6FEB" in css


def test_streamlit_config_toml_dark_theme():
    """Verify .streamlit/config.toml enforces the matching dark theme."""
    from pathlib import Path

    cfg_path = Path(app.__file__).resolve().parent / ".streamlit" / "config.toml"
    assert cfg_path.exists()
    content = cfg_path.read_text(encoding="utf-8")
    assert 'base = "dark"' in content
    assert 'backgroundColor = "#0D1117"' in content


def test_safe_ui_error_redacts_secrets_and_hides_traces():
    """UI error formatting never leaks API keys or raw Python/SDK stack traces."""
    raw = RuntimeError("Traceback (most recent call last): google.api_core key=AIzaSy12345678901234567890123456789012345")
    safe = app._safe_ui_error(raw)
    assert "AIzaSy" not in safe
    assert "Traceback" not in safe

    friendly = RuntimeError("Model failed with ghp_123456789012345678901234567890123456")
    safe_friendly = app._safe_ui_error(friendly)
    assert "ghp_" not in safe_friendly
    assert "[REDACTED]" in safe_friendly
