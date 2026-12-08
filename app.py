"""Issue-to-First-PR Guide

A professional developer tool that helps beginner open-source contributors
understand real GitHub issues and prepare to make their first pull request.
Built with Streamlit, GitHub REST API, and Gemma AI via google-genai.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

import streamlit as st
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Ensure local modules are accessible
sys.path.insert(0, os.path.dirname(__file__))

import github_utils
import llm
import agent
import demo_fixture
import diff_validator
import local_validator
import report_builder

load_dotenv()

# Set page configuration
st.set_page_config(
    page_title="Issue-to-First-PR Guide",
    page_icon="🐙",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Hide the in-app Streamlit header/toolbar area where supported.
# Note: this cannot hide the browser chrome or Streamlit Cloud's outer page UI.
st.markdown(
    """
    <style>
        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        div[data-testid="stToolbar"] {
            display: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# GitHub-inspired styling
GITHUB_CSS = """
<style>
/* Base Theme & Palette */
:root {
    --gh-bg: #0D1117;
    --gh-surface: #161B22;
    --gh-surface-subtle: #21262D;
    --gh-border: #30363D;
    --gh-text: #E6EDF3;
    --gh-text-secondary: #9198A1;
    --gh-green: #3FB950;
    --gh-green-bg: #238636;
    --gh-green-hover: #2EA043;
    --gh-blue: #58A6FF;
    --gh-blue-bg: #1F6FEB;
    --gh-blue-hover: #388BFD;
    --gh-purple: #8957E5;
    --gh-red: #F85149;
}

/* Dark Streamlit Top Header & Toolbar (fixes white header strip) */
header[data-testid="stHeader"] {
    background-color: var(--gh-bg) !important;
    border-bottom: 1px solid var(--gh-border) !important;
    color: var(--gh-text) !important;
}

[data-testid="stToolbar"] {
    background-color: transparent !important;
    color: var(--gh-text-secondary) !important;
}

[data-testid="stToolbar"] button {
    color: var(--gh-text-secondary) !important;
}

[data-testid="stToolbar"] button:hover {
    color: var(--gh-text) !important;
    background-color: var(--gh-surface-subtle) !important;
}

[data-testid="stDecoration"] {
    display: none !important;
}

[data-testid="stAppDeployButton"],
.stAppDeployButton {
    display: none !important;
}

/* Background & Main Container */
.stApp {
    background-color: var(--gh-bg);
    color: var(--gh-text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
}

.block-container {
    max-width: 980px !important;
    padding-top: 2.5rem !important;
    padding-bottom: 4rem !important;
}

@media (max-width: 640px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 1.5rem !important;
    }
    .gh-header {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.6rem;
    }
}

/* Streamlit's top chrome follows theme variables; target only its documented hooks. */
:root {
    color-scheme: dark;
    --background-color: #0D1117;
    --secondary-background-color: #161B22;
    --text-color: #E6EDF3;
}
[data-testid="stHeader"], [data-testid="stToolbar"] {
    background: #0D1117 !important;
    color: #E6EDF3 !important;
}
[data-testid="stHeader"] {
    border-bottom: 1px solid #30363D;
}
[data-testid="stToolbar"] {
    border: 0;
}
[data-testid="stToolbar"] [data-testid="stToolbarActions"] {
    display: none;
}
@media (max-width: 640px) {
    .block-container { padding-top: 1rem !important; }
    [data-testid="stHeader"] { min-height: 2.5rem; }
}

/* Header container */
.gh-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--gh-border);
    padding: 0.2rem 0 1rem;
    margin-bottom: 2.25rem;
}

.gh-header-left {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.gh-header-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--gh-text);
    margin: 0;
    line-height: 1.2;
}

.gh-header-subtitle {
    font-size: 0.82rem;
    color: var(--gh-text-secondary);
    margin: 0;
}

.gh-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.75rem;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    background-color: rgba(63, 185, 80, 0.12);
    border: 1px solid rgba(63, 185, 80, 0.4);
    color: var(--gh-green);
    font-weight: 500;
}

.gh-status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: var(--gh-green);
}

.gh-status-pill-warn {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.75rem;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    background-color: rgba(210, 153, 34, 0.12);
    border: 1px solid rgba(210, 153, 34, 0.4);
    color: #D29922;
    font-weight: 500;
}

/* Surface Cards */
.gh-card {
    background-color: var(--gh-surface);
    border: 1px solid var(--gh-border);
    border-radius: 12px;
    padding: 1.35rem;
    margin-bottom: 1.25rem;
}

/* Refined controls and result surfaces */
div[data-baseweb="input"] {
    min-height: 3rem;
    border-radius: 9px !important;
    background: #0D1117 !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
div[data-baseweb="input"]:focus-within {
    border-color: var(--gh-blue) !important;
    box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.16);
}
div.stButton > button, div[data-testid="stDownloadButton"] > button {
    min-height: 2.8rem;
    border-radius: 9px !important;
    transition: transform 0.15s ease, background-color 0.15s ease;
}
div.stButton > button:hover { transform: translateY(-1px); }
[data-testid="stExpander"] {
    border: 1px solid var(--gh-border) !important;
    border-radius: 10px !important;
    background: rgba(22, 27, 34, 0.72);
}
[data-testid="stAlert"] { border-radius: 10px; }
.gh-hero {
    position: relative;
    overflow: hidden;
    padding: 2rem 2rem 1.7rem;
    margin: 0 0 1.25rem;
    border: 1px solid rgba(88, 166, 255, 0.25);
    border-radius: 16px;
    background: radial-gradient(ellipse at 90% 0%, rgba(56, 139, 253, 0.18), transparent 48%),
                linear-gradient(145deg, #161B22 0%, #111820 100%);
}
.gh-hero h2 { font-size: clamp(1.65rem, 4vw, 2.35rem); letter-spacing: -0.04em; margin: 0 0 0.65rem; }
.gh-hero p { max-width: 680px; color: var(--gh-text-secondary); font-size: 1rem; line-height: 1.65; margin: 0; }
@media (max-width: 640px) {
    .gh-hero { padding: 1.35rem; border-radius: 12px; }
    .gh-header { margin-bottom: 1.25rem; }
}

/* Issue Metadata Header */
.gh-issue-badge-open {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.6rem;
    font-size: 0.8rem;
    font-weight: 600;
    border-radius: 12px;
    background-color: #238636;
    color: #ffffff;
}

.gh-issue-badge-closed {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.6rem;
    font-size: 0.8rem;
    font-weight: 600;
    border-radius: 12px;
    background-color: #8957E5;
    color: #ffffff;
}

.gh-label-pill {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    font-size: 0.75rem;
    font-weight: 500;
    border-radius: 10px;
    background-color: var(--gh-surface-subtle);
    border: 1px solid var(--gh-border);
    color: var(--gh-text-secondary);
    margin-right: 0.35rem;
    margin-top: 0.25rem;
}

/* Section Headings */
.gh-section-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--gh-text);
    border-bottom: 1px solid var(--gh-border);
    padding-bottom: 0.5rem;
    margin-top: 1.5rem;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.gh-section-num {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.85rem;
    color: var(--gh-blue);
    font-weight: 600;
}

/* File list card */
.gh-file-item {
    background-color: var(--gh-surface);
    border: 1px solid var(--gh-border);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
}

.gh-file-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.4rem;
}

.gh-file-path {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.88rem;
    color: var(--gh-blue);
    text-decoration: none;
    font-weight: 500;
}

.gh-file-path:hover {
    text-decoration: underline;
}

.gh-file-badge {
    font-size: 0.72rem;
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    background-color: rgba(63, 185, 80, 0.15);
    color: var(--gh-green);
    border: 1px solid rgba(63, 185, 80, 0.3);
}

.gh-badge-verified {
    font-size: 0.72rem;
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    background-color: rgba(63, 185, 80, 0.15);
    color: var(--gh-green);
    border: 1px solid rgba(63, 185, 80, 0.3);
    font-weight: 600;
}

.gh-badge-hypothesis {
    font-size: 0.72rem;
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    background-color: rgba(137, 87, 229, 0.15);
    color: #A371F7;
    border: 1px solid rgba(137, 87, 229, 0.3);
    font-weight: 600;
}

.gh-badge-unverified {
    font-size: 0.72rem;
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    background-color: rgba(210, 153, 34, 0.15);
    color: #D29922;
    border: 1px solid rgba(210, 153, 34, 0.3);
    font-weight: 600;
}

.gh-warning-box {
    background-color: rgba(210, 153, 34, 0.08);
    border: 1px solid rgba(210, 153, 34, 0.35);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin-bottom: 1.25rem;
}

.gh-file-reason {
    font-size: 0.85rem;
    color: var(--gh-text);
    margin: 0;
    line-height: 1.4;
}

/* Step list */
.gh-step-item {
    background-color: var(--gh-surface);
    border: 1px solid var(--gh-border);
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
}

.gh-step-badge {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--gh-green);
    background-color: rgba(63, 185, 80, 0.15);
    border: 1px solid rgba(63, 185, 80, 0.3);
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    flex-shrink: 0;
}

.gh-step-text {
    font-size: 0.88rem;
    color: var(--gh-text);
    line-height: 1.45;
}

/* Primary Button Styling */
div.stButton > button[kind="primary"] {
    background-color: var(--gh-green-bg) !important;
    color: #ffffff !important;
    border: 1px solid rgba(240, 246, 252, 0.1) !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.25rem !important;
    transition: background-color 0.15s ease !important;
}

div.stButton > button[kind="primary"]:hover {
    background-color: var(--gh-green-hover) !important;
    border-color: rgba(240, 246, 252, 0.2) !important;
}

/* Secondary Button Styling */
div.stButton > button[kind="secondary"] {
    background-color: var(--gh-surface-subtle) !important;
    color: var(--gh-text) !important;
    border: 1px solid var(--gh-border) !important;
    border-radius: 6px !important;
}

div.stButton > button[kind="secondary"]:hover {
    background-color: var(--gh-surface) !important;
    border-color: var(--gh-text-secondary) !important;
}

/* Blue Action Buttons: Offline Demo & Download Contribution Report */
div.st-key-offline_demo_btn button,
div.st-key-download_report_btn button,
div[data-testid="stDownloadButton"] > button {
    background-color: var(--gh-blue-bg) !important;
    color: #ffffff !important;
    border: 1px solid rgba(240, 246, 252, 0.15) !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    transition: background-color 0.15s ease !important;
}

div.st-key-offline_demo_btn button:hover,
div.st-key-download_report_btn button:hover,
div[data-testid="stDownloadButton"] > button:hover {
    background-color: var(--gh-blue-hover) !important;
    border-color: rgba(240, 246, 252, 0.28) !important;
    color: #ffffff !important;
}

/* Input Fields */
div[data-baseweb="input"] {
    background-color: var(--gh-bg) !important;
    border: 1px solid var(--gh-border) !important;
    border-radius: 6px !important;
}

div[data-baseweb="input"] input {
    color: var(--gh-text) !important;
}

/* Links */
a {
    color: var(--gh-blue) !important;
    text-decoration: none;
}
a:hover {
    text-decoration: underline;
}
</style>
"""
st.markdown(GITHUB_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize application session state variables."""
    if "guide_data" not in st.session_state:
        st.session_state.guide_data = None
    if "issue_meta" not in st.session_state:
        st.session_state.issue_meta = None
    if "repo_files" not in st.session_state:
        st.session_state.repo_files = []
    if "default_branch" not in st.session_state:
        st.session_state.default_branch = "main"
    if "verified_files" not in st.session_state:
        st.session_state.verified_files = []
    if "url_input" not in st.session_state:
        st.session_state.url_input = ""
    if "agent_state" not in st.session_state:
        st.session_state.agent_state = None
    if "retry_budget_remaining" not in st.session_state:
        st.session_state.retry_budget_remaining = 2
    if "last_error" not in st.session_state:
        st.session_state.last_error = ""
    if "is_demo_run" not in st.session_state:
        st.session_state.is_demo_run = False
    if "analysis_in_progress" not in st.session_state:
        st.session_state.analysis_in_progress = False
    if "retry_issue_url" not in st.session_state:
        st.session_state.retry_issue_url = ""
    if "fallback_model_input" not in st.session_state:
        st.session_state.fallback_model_input = ""


def render_header(api_key_configured: bool) -> None:
    """Render the compact GitHub-inspired application header."""
    status_html = (
        '<div class="gh-status-pill"><div class="gh-status-dot"></div>Ready</div>'
        if api_key_configured
        else '<div class="gh-status-pill-warn">⚠️ API Key Needed</div>'
    )

    header_html = f"""
    <div class="gh-header">
        <div class="gh-header-left">
            <svg height="24" viewBox="0 0 16 16" version="1.1" width="24" fill="#E6EDF3" aria-hidden="true">
                <path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"></path>
            </svg>
            <div>
                <p class="gh-header-title">Issue-to-First-PR Guide</p>
                <p class="gh-header-subtitle">Understand issues. Make your first contribution.</p>
            </div>
        </div>
        <div>{status_html}</div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)


def render_settings_drawer() -> tuple[str | None, str, str | None]:
    """Provide a collapsed configuration drawer without exposing configured secrets."""
    provider = llm.get_provider()
    env_key = (github_utils.read_secret_or_env("GROQ_API_KEY") if provider == "groq" else (
        github_utils.read_secret_or_env("GEMMA_API_KEY")
        or github_utils.read_secret_or_env("GEMINI_API_KEY")
    ))
    env_model = llm.get_provider_model(provider)
    env_fallback = github_utils.read_secret_or_env("GEMMA_FALLBACK_MODEL")
    env_token = github_utils.read_secret_or_env("GITHUB_TOKEN")

    with st.expander("⚙️ Provider & API Configuration", expanded=not bool(env_key)):
        col1, col2 = st.columns([1, 1])
        with col1:
            if env_key:
                st.caption(f"✅ {provider.title()} API key configured via environment or Streamlit secrets.")
            provider_name = "Groq" if provider == "groq" else "Gemini / Gemma"
            provider_key_name = "GROQ_API_KEY" if provider == "groq" else "GEMMA_API_KEY"
            api_key_input = st.text_input(
                f"{provider_name} API Key (Override)" if env_key else f"{provider_name} API Key",
                value="",
                type="password",
                placeholder="Configured via secrets/env" if env_key else "AIzaSy...",
                help=f"Reads {provider_key_name} from st.secrets or environment variables; optional session override.",
            )
            model_input = st.text_input(
                f"{provider_name} Model Identifier",
                value=env_model,
                placeholder=llm.DEFAULT_GROQ_MODEL if provider == "groq" else llm.DEFAULT_GEMMA_MODEL,
                help="Model identifier from GROQ_MODEL or GEMMA_MODEL for the selected provider.",
            )
            if provider == "google":
                fallback_input = st.text_input(
                    "Fallback Google Model (Optional)",
                    value=st.session_state.get("fallback_model_input") or env_fallback,
                    placeholder=llm.DEFAULT_GEMMA_MODEL,
                    help="Optional Google model used if the primary model remains unavailable after retries.",
                )
                st.session_state.fallback_model_input = (fallback_input or "").strip()
            else:
                st.session_state.fallback_model_input = ""
        with col2:
            if env_token:
                st.caption("✅ GitHub token configured via environment or Streamlit secrets.")
            github_token_input = st.text_input(
                "GitHub Token Override (Optional)" if env_token else "GitHub Personal Token (Optional)",
                value="",
                type="password",
                placeholder="Configured via secrets/env" if env_token else "ghp_...",
                help="Optional token to increase rate limit from 60 to 5,000 requests/hour.",
            )
            st.caption(
                "Default mode targets public GitHub repositories without a token. "
                "Keys are read only from st.secrets, environment variables, or this session input."
            )

    return (
        api_key_input.strip() if api_key_input else None,
        model_input.strip() if model_input else (llm.DEFAULT_GROQ_MODEL if provider == "groq" else llm.DEFAULT_GEMMA_MODEL),
        github_token_input.strip() if github_token_input else None,
    )


def _ui_text(value: Any) -> str:
    """HTML-escape untrusted text before interpolating into Streamlit markdown."""
    if value is None:
        return ""
    return github_utils.escape_html(str(value))


def _safe_issue_html_url(issue_meta: dict[str, Any]) -> str:
    """Return a GitHub issue URL only if it matches the bound owner/repo/number."""
    owner = str(issue_meta.get("owner", ""))
    repo = str(issue_meta.get("repo", ""))
    try:
        number = int(issue_meta.get("number"))
    except (TypeError, ValueError):
        return "#"
    fallback = f"https://github.com/{owner}/{repo}/issues/{number}"
    candidates = [issue_meta.get("html_url"), fallback]
    for candidate in candidates:
        if not candidate or not isinstance(candidate, str):
            continue
        try:
            parsed_owner, parsed_repo, parsed_number = github_utils.parse_issue_url(candidate)
        except ValueError:
            continue
        if parsed_owner == owner and parsed_repo == repo and parsed_number == number:
            return candidate
    return "#"


def _evidence_badge(evidence: Any) -> tuple[str, str]:
    """Return a known badge class and escaped label for an evidence string."""
    raw = str(evidence or "VERIFIED")
    upper = raw.upper()
    if "NOT VERIFIED" in upper:
        css_class = "gh-badge-unverified"
    elif "HYPOTHESIS" in upper:
        css_class = "gh-badge-hypothesis"
    else:
        css_class = "gh-badge-verified"
    return css_class, _ui_text(raw)


def render_issue_summary(issue_meta: dict[str, Any]) -> None:
    """Render a compact GitHub-style repository and issue summary card."""
    owner = _ui_text(issue_meta["owner"])
    repo = _ui_text(issue_meta["repo"])
    number = _ui_text(issue_meta["number"])
    title = _ui_text(issue_meta["title"])
    state = str(issue_meta.get("state", "open")).lower()
    html_url = _ui_text(_safe_issue_html_url(issue_meta))
    labels = issue_meta.get("labels", [])

    badge_class = "gh-issue-badge-open" if state == "open" else "gh-issue-badge-closed"
    state_label = "● Open" if state == "open" else "✓ Closed"

    labels_html = "".join(
        f'<span class="gh-label-pill">{_ui_text(lbl)}</span>' for lbl in labels
    )
    if not labels_html:
        labels_html = '<span style="color: var(--gh-text-secondary); font-size: 0.8rem;">No labels</span>'

    card_html = f"""
    <div class="gh-card">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: 0.5rem;">
            <div>
                <a href="https://github.com/{owner}/{repo}" target="_blank" rel="noopener noreferrer" style="font-size: 0.95rem; color: var(--gh-text-secondary); font-weight: 500;">
                    {owner} / <strong style="color: var(--gh-text);">{repo}</strong>
                </a>
            </div>
            <div>
                <span class="{badge_class}">{state_label}</span>
            </div>
        </div>
        <div style="font-size: 1.25rem; font-weight: 600; color: var(--gh-text); margin-bottom: 0.6rem;">
            {title} <span style="color: var(--gh-text-secondary); font-weight: 400;">#{number}</span>
        </div>
        <div style="margin-bottom: 0.75rem;">
            {labels_html}
        </div>
        <div style="font-size: 0.85rem; border-top: 1px solid var(--gh-border); padding-top: 0.6rem;">
            <a href="{html_url}" target="_blank" rel="noopener noreferrer">View original issue on GitHub ↗</a>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_guide_sections(
    guide: dict[str, Any],
    verified_files: list[dict[str, Any]],
    owner: str,
    repo: str,
    branch: str,
    active_api_key: str | None = None,
    target_model: str | None = None,
) -> None:
    """Render all structured contribution agent sections with evidence badges."""
    agent_state = st.session_state.get("agent_state")
    is_demo = bool(st.session_state.get("is_demo_run") or guide.get("demo_mode"))

    if is_demo:
        provenance = guide.get("provenance") or demo_fixture.DEMO_PROVENANCE
        st.info(f"⚡ **Offline Demo Mode**: {_ui_text(provenance)}")
    elif agent_state is not None and getattr(agent_state, "model_used", ""):
        if getattr(agent_state, "fallback_used", False):
            st.info(
                f"ℹ️ **Model Fallback Active**: {_ui_text(agent_state.fallback_reason)} "
                f"(Provider: {llm.get_provider().title()} · Model: `{_ui_text(agent_state.model_used)}`)"
            )
        else:
            st.caption(f"Provider: {llm.get_provider().title()} · Active Model: `{_ui_text(agent_state.model_used)}`")

    # Pre-checks & warnings banner
    warnings = guide.get("warnings") or (agent_state.warnings if agent_state else []) or []
    if warnings:
        warn_items = "".join(f"<li>{_ui_text(w)}</li>" for w in warnings)
        warn_html = f"""
        <div class="gh-warning-box">
            <div style="font-weight: 600; color: #D29922; margin-bottom: 0.35rem;">
                ⚠️ Repository & Issue Pre-Check Alerts
            </div>
            <ul style="margin: 0; padding-left: 1.25rem; font-size: 0.85rem; color: #E6EDF3; line-height: 1.5;">
                {warn_items}
            </ul>
        </div>
        """
        st.markdown(warn_html, unsafe_allow_html=True)

    # 01 — Issue Analysis
    difficulty = guide.get("difficulty", "") or (
        (agent_state.plan or {}).get("difficulty", "") if agent_state else ""
    )
    diff_badge = (
        f'<span class="gh-badge-hypothesis" style="margin-left: 0.5rem;">Difficulty: {_ui_text(difficulty)}</span>'
        if difficulty
        else ""
    )
    st.markdown(
        f'<div class="gh-section-title"><span class="gh-section-num">01</span> Issue Analysis {diff_badge}</div>',
        unsafe_allow_html=True,
    )
    summary_text = _ui_text(guide.get("summary", ""))
    st.markdown(
        f'<div class="gh-card" style="line-height: 1.6; font-size: 0.92rem;">{summary_text}</div>',
        unsafe_allow_html=True,
    )

    difficulty_reasons = guide.get("difficulty_reasons") or (
        (agent_state.plan or {}).get("difficulty_reasons", []) if agent_state else []
    )
    uncertainty_note = guide.get("uncertainty_note") or (
        (agent_state.plan or {}).get("uncertainty_note", "") if agent_state else ""
    )
    if difficulty_reasons or uncertainty_note:
        with st.expander("📊 Difficulty Rationale & Evidence Labels", expanded=False):
            if difficulty_reasons:
                st.markdown("**Evidence-based Reasons:**")
                for reason in difficulty_reasons:
                    st.markdown(f"- {_ui_text(reason)}")
            if uncertainty_note:
                st.caption(f"Uncertainty note: {_ui_text(uncertainty_note)}")

    # 02 — Repository Context
    if agent_state and (agent_state.repo_meta or agent_state.omitted_context or agent_state.contributing_content):
        st.markdown(
            '<div class="gh-section-title"><span class="gh-section-num">02</span> Repository Context</div>',
            unsafe_allow_html=True,
        )
        meta = agent_state.repo_meta or {}
        contrib_found = (
            bool(agent_state.contributing_content)
            and agent_state.contributing_content != "CONTRIBUTING guide not found."
        )
        prs_info = agent_state.existing_prs or {}
        related_prs = prs_info.get("related_prs") or []
        context_html = f"""
        <div class="gh-card" style="font-size: 0.88rem; line-height: 1.6;">
            <div><strong>Language:</strong> {_ui_text(meta.get('language') or 'Unknown')} &nbsp;|&nbsp;
            <strong>Stars:</strong> {_ui_text(meta.get('stars', 'N/A'))} &nbsp;|&nbsp;
            <strong>License:</strong> {_ui_text(meta.get('license') or 'Unspecified')} &nbsp;|&nbsp;
            <strong>Branch:</strong> <code>{_ui_text(branch)}</code></div>
            <div><strong>CONTRIBUTING guide:</strong> {'Located (VERIFIED)' if contrib_found else 'Not found (NOT VERIFIED)'} &nbsp;|&nbsp;
            <strong>Related Open PRs:</strong> {len(related_prs)}</div>
        </div>
        """
        st.markdown(context_html, unsafe_allow_html=True)
        if agent_state.omitted_context:
            with st.expander("⚠️ Truncated or Omitted Context Warnings", expanded=False):
                for note in agent_state.omitted_context:
                    st.warning(_ui_text(note))

    # 03 — Agent Plan
    st.markdown(
        '<div class="gh-section-title"><span class="gh-section-num">03</span> Agent Plan</div>',
        unsafe_allow_html=True,
    )
    steps = guide.get("steps") or guide.get("implementation_steps") or []
    if steps:
        for idx, step_desc in enumerate(steps, 1):
            clean_step = str(step_desc)
            if clean_step.lower().startswith(f"step {idx}:"):
                clean_step = clean_step[len(f"step {idx}:") :].strip()

            step_html = f"""
            <div class="gh-step-item">
                <span class="gh-step-badge">Step {idx}</span>
                <div class="gh-step-text">{_ui_text(clean_step)}</div>
            </div>
            """
            st.markdown(step_html, unsafe_allow_html=True)
    else:
        st.write("No steps provided.")

    if agent_state and (agent_state.findings or agent_state.tool_results):
        with st.expander("🔍 Agent Verification & Audit Trail", expanded=False):
            st.markdown(f"**Iterations used:** {agent_state.iteration}/{agent_state.max_iterations}")
            if agent_state.findings:
                st.markdown("**Evidence Log:**")
                for finding in agent_state.findings:
                    fact = finding.get("fact", "")
                    ev = finding.get("evidence_level", "VERIFIED")
                    src = finding.get("source", "agent")
                    badge_cls, ev_label = _evidence_badge(ev)
                    st.markdown(
                        f"- <span class=\"{badge_cls}\">[{ev_label}]</span> {_ui_text(fact)} *(source: {_ui_text(src)})*",
                        unsafe_allow_html=True,
                    )

    # 04 — Files to Investigate
    st.markdown(
        '<div class="gh-section-title"><span class="gh-section-num">04</span> Files to Investigate</div>',
        unsafe_allow_html=True,
    )

    if verified_files:
        st.caption(
            "Every file path below is verified against the repository file tree. "
            "Purpose/fix hypotheses are only VERIFIED when file contents were inspected."
        )
        fetched_map = agent_state.fetched_files if agent_state else {}
        for item in verified_files:
            file_path = item["path"]
            reason = item.get("reason", "Identified as relevant to the issue.")
            file_url = github_utils.build_github_file_url(owner, repo, branch, file_path)
            inspected = file_path in fetched_map
            ev_default = "VERIFIED" if inspected else "AI HYPOTHESIS"
            badge_cls, evidence_label = _evidence_badge(item.get("evidence_level", ev_default))
            tree_tag = "Path verified in tree" + (" · Content inspected" if inspected else " · Purpose is hypothesis")

            file_card_html = f"""
            <div class="gh-file-item">
                <div class="gh-file-header">
                    <a href="{_ui_text(file_url)}" target="_blank" rel="noopener noreferrer" class="gh-file-path">📄 {_ui_text(file_path)} ↗</a>
                    <span class="{badge_cls}">{evidence_label} · {_ui_text(tree_tag)}</span>
                </div>
                <p class="gh-file-reason">{_ui_text(reason)}</p>
            </div>
            """
            st.markdown(file_card_html, unsafe_allow_html=True)
    else:
        st.info(
            "No specific repository files could be conclusively verified against the repository's "
            "file tree for this issue. You may need to explore the project structure manually."
        )

    # 05 — Proposed Changes (Phase 2)
    proposed_diff = ""
    patch_val = None
    if agent_state is not None:
        proposed_diff = (agent_state.proposed_diff or guide.get("proposed_diff") or "").strip()
        patch_val = agent_state.patch_validation
        st.markdown(
            '<div class="gh-section-title"><span class="gh-section-num">05</span> Proposed Changes</div>',
            unsafe_allow_html=True,
        )
        if not is_demo and active_api_key:
            if st.button(
                "🔧 Generate & Validate Diff (`git apply --check`)" if not proposed_diff else "🔄 Re-validate Diff",
                key="validate_diff_btn",
                type="secondary",
            ):
                with st.spinner("Validating unified diff against shallow clone..."):
                    diff_out, pv_res = diff_validator.generate_and_validate_diff(
                        issue_data=agent_state.issue_data or {},
                        plan=agent_state.plan,
                        fetched_files=agent_state.fetched_files,
                        repo_files=agent_state.repo_files,
                        owner=owner,
                        repo=repo,
                        branch=branch,
                        api_key=active_api_key,
                        model_name=target_model,
                        initial_diff=proposed_diff,
                        clone_from_github=True,
                        fallback_model=st.session_state.get("fallback_model_input") or None,
                    )
                    agent_state.proposed_diff = diff_out
                    agent_state.patch_validation = {
                        "status": pv_res.status,
                        "exit_code": pv_res.exit_code,
                        "output": pv_res.output,
                        "affected_files": pv_res.affected_files,
                        "validation_scope": pv_res.validation_scope,
                        "attempts": pv_res.attempts,
                        "disclaimer": pv_res.disclaimer,
                    }
                    st.rerun()

        if proposed_diff:
            st.code(proposed_diff, language="diff")
            if patch_val:
                p_status = patch_val.get("status", "NOT_VALIDATED")
                p_code = patch_val.get("exit_code")
                p_scope = patch_val.get("validation_scope", "unknown")
                if p_status == "APPLIES_CLEANLY":
                    st.success(f"Patch validation: `{p_status}` (exit code {p_code}, scope: `{p_scope}`)")
                elif p_status == "NOT_VALIDATED":
                    st.warning(f"Patch validation: `{p_status}` — {_ui_text(patch_val.get('output', ''))}")
                else:
                    st.error(f"Patch validation: `{p_status}` (exit code {p_code})")
                if patch_val.get("output"):
                    st.code(patch_val["output"], language="text")
                st.caption(
                    patch_val.get(
                        "disclaimer",
                        "Patch applicability confirms syntax/context only; it is NOT proof of correctness or passing tests.",
                    )
                )
        else:
            st.info("No unified diff generated yet. Fetch files or click 'Generate & Validate Diff' above.")

    # 06 — Test Results (Phase 3 — Explicit Approval & Cloud Guard)
    if agent_state is not None:
        st.markdown(
            '<div class="gh-section-title"><span class="gh-section-num">06</span> Test Results</div>',
            unsafe_allow_html=True,
        )
        tr = agent_state.local_test_result
        if tr:
            t_status = tr.get("status", "NOT RUN")
            if t_status == "PASSED":
                st.success(f"Test status: `{t_status}` (`{tr.get('command')}`, exit code {tr.get('exit_code')})")
            elif t_status == "NOT RUN":
                st.info("Test status: `NOT RUN`")
            else:
                st.warning(f"Test status: `{t_status}` (exit code {tr.get('exit_code')})")
            if tr.get("network_disclosure"):
                st.caption(tr["network_disclosure"])
            if tr.get("output"):
                st.code(tr["output"], language="text")
        else:
            st.info("Test status: **NOT RUN** (no local code has been executed).")

        is_cloud, cloud_reason = local_validator.is_streamlit_cloud()
        if is_cloud:
            st.warning(
                f"Local test execution is disabled in Streamlit Community Cloud ({cloud_reason}). "
                "Clone this app locally to run approved test validation."
            )
        elif is_demo:
            st.caption("Offline demo mode never executes repository code. Runtime test results remain `NOT RUN`.")
        elif proposed_diff:
            detected_cmds = local_validator.detect_test_commands(
                repo_files=agent_state.repo_files,
                fetched_files=agent_state.fetched_files,
                readme_text=agent_state.readme_content,
                contributing_text=agent_state.contributing_content,
            )
            cmd_options = [c.command for c in detected_cmds] or list(local_validator.ALLOWED_TEST_COMMANDS.keys())
            selected_cmd = st.selectbox(
                "Allowlisted Test Command",
                options=cmd_options,
                key="local_test_cmd_select",
                help="Only static allowlisted test runner commands may be executed.",
            )
            st.caption(
                "Safety: clones public repo at pinned revision into a fresh temp directory, "
                "applies the diff there only, strips all API keys/tokens, and cleans up after execution. "
                "Network access is NOT kernel-isolated."
            )
            approved_exec = st.checkbox(
                f"I explicitly approve running `{selected_cmd}` locally inside an isolated temporary clone.",
                key="approve_local_exec_cb",
            )
            if st.button(
                "▶️ Run Approved Local Tests",
                disabled=not approved_exec,
                type="secondary",
                key="run_local_tests_btn",
            ):
                with st.spinner(f"Running `{selected_cmd}` in temporary clone..."):
                    res = local_validator.run_local_validation(
                        owner=owner,
                        repo=repo,
                        branch=branch,
                        diff_text=proposed_diff,
                        command=selected_cmd,
                        approved=approved_exec,
                        repo_files=agent_state.repo_files,
                    )
                    agent_state.local_test_result = {
                        "status": res.status,
                        "command": res.command,
                        "exit_code": res.exit_code,
                        "output": res.output,
                        "pinned_revision": res.pinned_revision,
                        "network_isolated": res.network_isolated,
                        "network_disclosure": res.network_disclosure,
                    }
                    st.rerun()

    # 07 — Pull Request Draft & Final Report (Phase 4)
    st.markdown(
        '<div class="gh-section-title"><span class="gh-section-num">07</span> Pull Request Draft & Final Report</div>',
        unsafe_allow_html=True,
    )
    pr_title = guide.get("pr_title", "")
    pr_description = guide.get("pr_description", "")

    st.markdown("**Suggested PR Title**")
    st.code(pr_title, language="text")

    st.markdown("**Suggested PR Description**")
    st.code(pr_description, language="markdown")

    if agent_state is not None:
        report_md = report_builder.render_markdown_report(
            state=agent_state,
            verified_files=verified_files,
            patch_validation=agent_state.patch_validation,
            local_test_result=agent_state.local_test_result,
        )
        with st.expander("📄 Full 11-Section Contribution Report (Markdown)", expanded=False):
            st.markdown(report_md)
        st.download_button(
            label="⬇️ Download Contribution Report (.md)",
            data=report_md,
            file_name=f"contribution-report-{owner}-{repo}-{agent_state.issue_number}.md",
            mime="text/markdown",
            type="secondary",
            key="download_report_btn",
        )


def handle_example_click(example_url: str) -> None:
    """Populate input field with example URL."""
    st.session_state.url_input = example_url


def _execute_agent_workflow(
    target_issue_url: str,
    active_api_key: str | None,
    target_model: str,
    github_token_override: str | None,
    is_demo: bool,
    fallback_model: str | None = None,
    resume_state: agent.AgentState | None = None,
) -> None:
    """Run the agent workflow inside st.status and populate session state."""
    status_title = "Running offline demo agent..." if is_demo else "Agent analyzing issue & repository..."
    should_rerun = False
    try:
        with st.status(status_title, expanded=True) as status:
            def on_status_update(message: str) -> None:
                status.update(label=message)

            agent_state = agent.run_agent(
                issue_url=target_issue_url,
                api_key=active_api_key or "",
                model_name=target_model,
                github_token=github_token_override,
                on_status=on_status_update,
                demo_mode=is_demo,
                fallback_model=fallback_model,
                resume_state=resume_state,
                provider=llm.get_provider(),
            )

            if agent_state.errors and not agent_state.final_report:
                status.update(label="Agent encountered errors", state="error")
                st.session_state.agent_state = agent_state
                st.session_state.last_error = _safe_ui_error(
                    RuntimeError("; ".join(agent_state.errors))
                )
                st.session_state.url_input = target_issue_url
                st.session_state.retry_issue_url = target_issue_url
                logger.warning(
                    "Agent workflow halted with errors for %s: %s",
                    target_issue_url,
                    github_utils.redact_secrets("; ".join(agent_state.errors)),
                )
                should_rerun = True
            else:
                guide = agent_state.final_report or {}
                raw_files = guide.get("likely_files") or guide.get("files_to_modify") or []
                normalized_files = []
                for item in raw_files:
                    if isinstance(item, str):
                        normalized_files.append({"path": item, "reason": "Identified by agent."})
                    elif isinstance(item, dict):
                        normalized_files.append(item)

                verified_files = github_utils.filter_valid_files(
                    normalized_files, agent_state.repo_files
                )

                st.session_state.guide_data = guide
                st.session_state.issue_meta = agent_state.issue_data
                st.session_state.repo_files = agent_state.repo_files
                st.session_state.default_branch = agent_state.default_branch
                st.session_state.verified_files = verified_files
                st.session_state.agent_state = agent_state
                st.session_state.is_demo_run = is_demo
                st.session_state.last_error = ""
                st.session_state.retry_issue_url = target_issue_url

                status.update(label="Guide generated successfully!", state="complete")
                should_rerun = True

    except Exception as exc:
        logger.warning(
            "Unhandled error during agent workflow for %s: %s",
            target_issue_url,
            github_utils.redact_secrets(str(exc)),
        )
        st.session_state.last_error = _safe_ui_error(exc)
        st.session_state.url_input = target_issue_url
        st.session_state.retry_issue_url = target_issue_url
        should_rerun = True
    finally:
        st.session_state.analysis_in_progress = False

    if should_rerun:
        st.rerun()


def _safe_ui_error(exc: Exception) -> str:
    """Return user-facing safe errors without provider response bodies or credentials."""
    text = github_utils.redact_secrets(str(exc))
    if any(secret in text.lower() for secret in ("traceback", "google.api_core", "httpx.", "requests.")):
        return "Analysis failed due to a provider or network error. Check your settings and retry."
    return text[:700]


def main() -> None:
    """Application main entry point and workflow orchestration."""
    init_session_state()

    # Analysis runs synchronously in this script execution. If Streamlit starts
    # a new execution, no prior analysis call is still running; recover a flag
    # left behind by an interrupted execution.
    st.session_state.analysis_in_progress = False

    selected_provider = llm.get_provider()
    configured_env_key = (github_utils.read_secret_or_env("GROQ_API_KEY") if selected_provider == "groq" else (
        github_utils.read_secret_or_env("GEMMA_API_KEY")
        or github_utils.read_secret_or_env("GEMINI_API_KEY")
    ))
    api_key_override, target_model, github_token_override = render_settings_drawer()

    active_api_key = api_key_override or configured_env_key
    fallback_model = st.session_state.get("fallback_model_input") or None
    render_header(api_key_configured=bool(active_api_key))

    # If guide already generated, display results interface
    if st.session_state.guide_data and st.session_state.issue_meta:
        render_issue_summary(st.session_state.issue_meta)
        render_guide_sections(
            st.session_state.guide_data,
            st.session_state.verified_files,
            st.session_state.issue_meta["owner"],
            st.session_state.issue_meta["repo"],
            st.session_state.default_branch,
            active_api_key=active_api_key,
            target_model=target_model,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("← Analyze another issue", type="secondary"):
                st.session_state.guide_data = None
                st.session_state.issue_meta = None
                st.session_state.verified_files = []
                st.session_state.repo_files = []
                st.session_state.url_input = ""
                st.session_state.retry_issue_url = ""
                st.session_state.agent_state = None
                st.session_state.is_demo_run = False
                st.session_state.last_error = ""
                st.session_state.retry_budget_remaining = 2
                st.session_state.analysis_in_progress = False
                st.rerun()
        return

    # Main input interface (Issue Input)
    st.markdown(
        """
        <div class="gh-hero">
            <h2 style="font-weight: 700; color: #E6EDF3;">
                Find your path to a first PR.
            </h2>
            <p>
                Turn a public GitHub issue into a clear contribution plan. Explore the codebase, review verified files,
                and get practical next steps. Start with the offline demo—no API key required.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    issue_url = st.text_input(
        "GitHub Issue URL",
        value=st.session_state.url_input,
        placeholder="https://github.com/owner/repository/issues/123",
        help="Paste a link to any public GitHub issue.",
    )

    col_btn, col_demo, col_ex = st.columns([1.2, 1.3, 2])
    with col_btn:
        generate_clicked = st.button(
            "Generate Guide",
            type="primary",
            disabled=st.session_state.analysis_in_progress,
        )

    with col_demo:
        demo_clicked = st.button(
            "⚡ Offline Demo",
            type="secondary",
            key="offline_demo_btn",
            disabled=st.session_state.analysis_in_progress,
            help="Run offline walkthrough with pallets/flask#4989 (no API key needed)",
        )

    with col_ex:
        st.caption("Public GitHub issues & offline demo supported.")

    example_url = "https://github.com/pallets/flask/issues/4989"
    st.markdown(
        f"""
        <div style="margin-top: 0.5rem; font-size: 0.8rem; color: var(--gh-text-secondary);">
            Example: <code style="color: var(--gh-blue); background: transparent;">{example_url}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    retry_clicked = False
    if st.session_state.last_error:
        st.error(st.session_state.last_error)
        used = getattr(st.session_state.agent_state, "model_used", "") if st.session_state.agent_state else ""
        fb_note = f" · Fallback: {fallback_model}" if fallback_model else ""
        st.caption(f"Provider: {llm.get_provider().title()} · Model: {used or target_model}{fb_note}")
        rem = st.session_state.retry_budget_remaining
        if rem > 0:
            retry_clicked = st.button(
                f"🔄 Retry Analysis ({rem} attempt{'s' if rem != 1 else ''} remaining)",
                type="secondary",
                key="retry_agent_btn",
                disabled=st.session_state.analysis_in_progress,
            )
        else:
            st.warning("Retry budget exhausted (0 attempts remaining). Check your URL, token, or try Offline Demo.")

    if generate_clicked or demo_clicked or retry_clicked:
        if st.session_state.analysis_in_progress:
            st.info("Analysis is already running.")
            return
        is_demo = bool(demo_clicked)
        target_issue_url = demo_fixture.DEMO_ISSUE_URL if is_demo else (
            st.session_state.retry_issue_url if retry_clicked else (issue_url or st.session_state.url_input or "")
        ).strip()

        resume_state: agent.AgentState | None = None
        if retry_clicked:
            if st.session_state.retry_budget_remaining <= 0:
                st.warning("Retry budget exhausted.")
                return
            st.session_state.retry_budget_remaining -= 1
            resume_state = st.session_state.agent_state
        elif generate_clicked:
            st.session_state.retry_budget_remaining = 2
            st.session_state.last_error = ""
            st.session_state.agent_state = None
            st.session_state.guide_data = None
            st.session_state.issue_meta = None
            st.session_state.verified_files = []
            st.session_state.repo_files = []
            st.session_state.url_input = target_issue_url
            st.session_state.retry_issue_url = target_issue_url

        if not is_demo:
            if not target_issue_url:
                st.error("Please enter a GitHub issue URL to continue.")
                return

            if not active_api_key:
                st.error(
                    f"{selected_provider.title()} API credentials are not configured. "
                    f"Please configure {'GROQ_API_KEY' if selected_provider == 'groq' else 'GEMMA_API_KEY'} in your .env file, Streamlit secrets, or expand "
                    "'Provider & API Configuration' above, or click '⚡ Offline Demo'."
                )
                return

            try:
                github_utils.parse_issue_url(target_issue_url)
            except ValueError as exc:
                st.error(_safe_ui_error(exc))
                return

        st.session_state.analysis_in_progress = True
        _execute_agent_workflow(
            target_issue_url=target_issue_url,
            active_api_key=active_api_key,
            target_model=target_model,
            github_token_override=github_token_override,
            is_demo=is_demo,
            fallback_model=fallback_model,
            resume_state=resume_state,
        )


if __name__ == "__main__":
    main()
