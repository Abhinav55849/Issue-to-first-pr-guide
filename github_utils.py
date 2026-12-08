"""GitHub API integration utilities for Issue-to-First-PR Guide.

Handles safe URL parsing, issue metadata retrieval, README fetching,
file tree exploration, candidate file selection, path verification,
repository metadata, contributing guidance, file fetching, and PR checks.
"""

from __future__ import annotations

import base64
import hashlib
import html as html_module
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

load_dotenv()

GITHUB_API = "https://api.github.com"
DEFAULT_TIMEOUT = 20
MAX_FETCH_FILE_SIZE = 100_000  # 100 KB default cap for fetched files
MAX_SEARCH_CANDIDATES = 8
MAX_SEARCH_FILE_BYTES = 50_000
MAX_SEARCH_TOTAL_BYTES = 160_000
MAX_CONTENT_MATCHES = 20
CACHE_TTL_SECONDS = 120

# Hosts GitHub Contents API may redirect to when serving raw file bytes.
ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "raw.githubusercontent.com",
        "objects.githubusercontent.com",
        "codeload.github.com",
    }
)

_SECRET_REDACT_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9_]{20,}"),
    re.compile(r"gho_[A-Za-z0-9_]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"ghu_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[A-Za-z0-9\-_]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_.~+/]+=*"),
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
]

_response_cache: dict[tuple, tuple[float, str | None, dict | list]] = {}


def clear_response_cache() -> None:
    """Clear the in-memory GitHub response/ETag cache."""
    _response_cache.clear()


def read_secret_or_env(name: str, default: str = "") -> str:
    """Read a configuration value or secret from environment variables or st.secrets.

    Never raises if Streamlit secrets are not configured.
    """
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if name in st.secrets:
            secret_val = st.secrets[name]
            if secret_val is not None:
                return str(secret_val).strip()
    except Exception:
        pass
    return default


def _token_fingerprint(token: str) -> str:
    """Return a non-reversible fingerprint so authenticated caches never collide."""
    if not token:
        return "public"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def parse_issue_url(issue_url: str) -> tuple[str, str, int]:
    """Extract owner, repository name, and issue number from a GitHub issue URL.

    Safely handles trailing slashes, URL query parameters, and fragments.
    Explicitly rejects pull request URLs and invalid formats with clear error messages.
    """
    if not issue_url or not isinstance(issue_url, str):
        raise ValueError("Please provide a valid GitHub issue URL.")

    clean_url = issue_url.strip()
    parsed = urlparse(clean_url)

    # Require HTTPS scheme
    if parsed.scheme.lower() != "https":
        raise ValueError(
            "Only HTTPS GitHub URLs are accepted. "
            "Expected format: https://github.com/owner/repository/issues/123"
        )

    # Reject credentials embedded in the URL (user:pass@host)
    if parsed.username or parsed.password:
        raise ValueError(
            "GitHub issue URLs must not include usernames or passwords."
        )

    # Validate hostname — strict match to block lookalike domains
    netloc = parsed.netloc.lower()
    if "@" in netloc:
        raise ValueError(
            "Invalid host. Expected a GitHub URL (github.com)."
        )
    host_only = netloc.split(":")[0]
    port = parsed.port
    if port not in (None, 443):
        raise ValueError(
            "Invalid GitHub URL port. Only the default HTTPS port is accepted."
        )
    if host_only not in ("github.com", "www.github.com"):
        raise ValueError(
            "Invalid host. Expected a GitHub URL (github.com). "
            "Received: " + host_only[:80]
        )

    # Clean path from leading/trailing slashes
    path = parsed.path.strip("/")
    parts = path.split("/")

    # Detect pull request URLs explicitly
    if len(parts) >= 4 and parts[2].lower() == "pull":
        raise ValueError(
            "The provided URL points to a pull request, not a regular issue. "
            "Please provide an issue URL (e.g., https://github.com/owner/repository/issues/123)."
        )

    # Expected pattern: {owner}/{repo}/issues/{issue_number}
    pattern = r"^([^/]+)/([^/]+)/issues/(\d+)$"
    match = re.match(pattern, path)

    if not match:
        raise ValueError(
            "Invalid GitHub issue URL format. "
            "Expected format: https://github.com/owner/repository/issues/123"
        )

    owner, repo, issue_number_str = match.groups()
    try:
        issue_number = int(issue_number_str)
    except ValueError as exc:
        raise ValueError(f"Invalid issue number: {issue_number_str}") from exc

    return owner, repo, issue_number


def redact_secrets(text: str) -> str:
    """Replace token-like substrings so they never appear in logs or errors."""
    if not text:
        return ""
    result = str(text)
    for pattern in _SECRET_REDACT_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    result = re.sub(
        r"(?i)(authorization|x-api-key|api[_-]?key)\s*[:=]\s*\S+",
        r"\1: [REDACTED]",
        result,
    )
    return result


def get_headers(token: str | None = None) -> dict[str, str]:
    """Construct standard GitHub REST API headers with optional authentication."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Issue-to-First-PR-Guide",
    }

    auth_token = (token or read_secret_or_env("GITHUB_TOKEN")).strip()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    return headers


def _format_ratelimit_reset(reset_header: Any) -> str:
    """Format a GitHub x-ratelimit-reset epoch header when explicitly present."""
    if not reset_header or not str(reset_header).strip().isdigit():
        return ""
    epoch = int(str(reset_header).strip())
    reset_dt = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return f" Rate limit resets at {reset_dt} (epoch {epoch})."


def github_get(
    endpoint: str,
    token: str | None = None,
    params: dict | None = None,
    use_cache: bool = True,
) -> dict | list:
    """Send a GET request to the GitHub REST API with ETag support, caching, and timeouts.

    Responses are cached by endpoint, params, and a non-reversible token fingerprint
    for a short TTL. Raw tokens are never stored in cache keys.
    """
    clean_endpoint = endpoint.lstrip("/")
    url = f"{GITHUB_API}/{clean_endpoint}"
    auth_token = (token or read_secret_or_env("GITHUB_TOKEN")).strip()
    headers = get_headers(auth_token)
    cache_key = (
        clean_endpoint,
        tuple(sorted((params or {}).items())),
        _token_fingerprint(auth_token),
    )
    now = time.time()
    cached_entry = _response_cache.get(cache_key) if use_cache else None
    if cached_entry is not None:
        stored_at, cached_etag, cached_payload = cached_entry
        if now - stored_at < CACHE_TTL_SECONDS:
            return cached_payload
        if cached_etag:
            headers["If-None-Match"] = cached_etag

    try:
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=DEFAULT_TIMEOUT,
        )
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Request to GitHub API timed out. Please check your network connection and try again."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(
            redact_secrets(f"Could not connect to GitHub API: {exc}")
        ) from exc

    if response.status_code == 304 and cached_entry is not None:
        _, cached_etag, cached_payload = cached_entry
        _response_cache[cache_key] = (now, cached_etag, cached_payload)
        return cached_payload

    if response.status_code == 404:
        raise RuntimeError(
            "GitHub resource not found (HTTP 404). Check the repository and issue URL, "
            "and ensure the repository is public. Private repositories require a token "
            "with repository read access; without a token this app only supports public repos."
        )

    if response.status_code == 401:
        raise RuntimeError(
            "GitHub authentication failed (HTTP 401). Please verify your GITHUB_TOKEN."
        )

    if response.status_code in (403, 429):
        resp_headers = getattr(response, "headers", {}) or {}
        rate_limit_remaining = resp_headers.get("x-ratelimit-remaining")
        rate_limit_reset = resp_headers.get("x-ratelimit-reset")
        if rate_limit_remaining == "0" or response.status_code == 429:
            msg = (
                "GitHub API rate limit exceeded. "
                "Configure a personal GITHUB_TOKEN in your environment to increase rate limits."
            )
            msg += _format_ratelimit_reset(rate_limit_reset)
            raise RuntimeError(msg)
        raise RuntimeError(
            "GitHub API access was denied (HTTP 403). The repository may be private, "
            "inaccessible, or the token may lack permission. Default mode is public repositories only."
        )

    if not response.ok:
        snippet = redact_secrets((response.text or "")[:200])
        raise RuntimeError(
            f"GitHub API returned HTTP {response.status_code}: {snippet}"
        )

    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError as exc:
        raise RuntimeError("GitHub returned an invalid JSON response.") from exc

    if use_cache:
        resp_headers = getattr(response, "headers", {}) or {}
        etag = resp_headers.get("ETag") or resp_headers.get("etag")
        _response_cache[cache_key] = (now, etag, payload)
        if len(_response_cache) > 64:
            oldest = min(_response_cache, key=lambda k: _response_cache[k][0])
            _response_cache.pop(oldest, None)
    return payload


def cached_public_get(endpoint: str, params_items: tuple[tuple[str, str], ...] = ()) -> dict | list:
    """Cached helper for public unauthenticated GitHub reads using st.cache_data when available.

    Never accepts or caches secrets or private repository credentials.
    """
    try:
        import streamlit as st

        @st.cache_data(ttl=CACHE_TTL_SECONDS, max_entries=64, show_spinner=False)
        def _st_cached_get(ep: str, p_items: tuple[tuple[str, str], ...]) -> dict | list:
            return github_get(ep, token="", params=dict(p_items) if p_items else None, use_cache=True)

        return _st_cached_get(endpoint, params_items)
    except Exception:
        return github_get(endpoint, token="", params=dict(params_items) if params_items else None, use_cache=True)


def get_issue(issue_url: str, token: str | None = None) -> dict:
    """Fetch an issue and return structured fields needed by the application.

    Includes assignees and comment count for pre-check analysis.
    """
    owner, repo, issue_number = parse_issue_url(issue_url)

    data = github_get(f"repos/{owner}/{repo}/issues/{issue_number}", token=token)

    if not isinstance(data, dict):
        raise RuntimeError("Unexpected response structure from GitHub issues API.")

    # GitHub issues API returns pull requests as issues with a 'pull_request' key
    if "pull_request" in data:
        raise ValueError(
            "The provided URL points to a pull request, not a regular issue."
        )

    labels = []
    for item in data.get("labels", []):
        if isinstance(item, dict) and "name" in item:
            labels.append(item["name"])
        elif isinstance(item, str):
            labels.append(item)

    body = data.get("body")
    if not body or not body.strip():
        body = "No issue description provided."

    # Extract assignees
    assignees = []
    for assignee in data.get("assignees", []):
        if isinstance(assignee, dict) and "login" in assignee:
            assignees.append(assignee["login"])

    return {
        "owner": owner,
        "repo": repo,
        "number": issue_number,
        "title": data.get("title", ""),
        "body": body,
        "state": data.get("state", "unknown"),
        "html_url": data.get("html_url", issue_url),
        "labels": labels,
        "assignees": assignees,
        "comments_count": data.get("comments", 0),
        "created_at": data.get("created_at", ""),
        "comments": get_issue_comments(owner, repo, issue_number, token=token),
    }


def get_readme(owner: str, repo: str, token: str | None = None) -> str:
    """Fetch the repository README content, returning a fallback string if unavailable."""
    try:
        data = github_get(f"repos/{owner}/{repo}/readme", token=token)
        if isinstance(data, dict) and "content" in data:
            content_encoded = data["content"]
            decoded_bytes = base64.b64decode(content_encoded)
            return decoded_bytes.decode("utf-8", errors="replace")
    except Exception:
        # Gracefully fall back if README doesn't exist or decoding fails
        pass

    return "README unavailable."


def get_file_tree(
    owner: str,
    repo: str,
    token: str | None = None,
) -> tuple[list[str], str]:
    """Return all repository blob file paths and default branch name."""
    repo_data = github_get(f"repos/{owner}/{repo}", token=token)
    if not isinstance(repo_data, dict):
        raise RuntimeError("Failed to fetch repository information.")

    default_branch = repo_data.get("default_branch")
    if not default_branch:
        raise RuntimeError("Could not determine the repository's default branch.")

    branch_data = github_get(
        f"repos/{owner}/{repo}/branches/{default_branch}",
        token=token,
    )
    if not isinstance(branch_data, dict):
        raise RuntimeError("Failed to fetch default branch data.")

    commit_sha = branch_data.get("commit", {}).get("sha")
    if not commit_sha:
        raise RuntimeError("Could not determine latest commit SHA for default branch.")

    tree_data = github_get(
        f"repos/{owner}/{repo}/git/trees/{commit_sha}",
        token=token,
        params={"recursive": "1"},
    )
    if not isinstance(tree_data, dict):
        raise RuntimeError("Failed to fetch repository file tree.")

    tree_items = tree_data.get("tree", [])
    if tree_data.get("truncated"):
        # Caller can surface this; we still return the partial blob list.
        pass
    paths = [
        item["path"]
        for item in tree_items
        if isinstance(item, dict)
        and item.get("type") == "blob"
        and "path" in item
        and isinstance(item["path"], str)
    ]

    return paths, default_branch


def normalize_path(path: str) -> str:
    """Normalize file path for consistent matching across operating systems."""
    cleaned = path.strip().replace("\\", "/")
    # Remove leading ./ or /
    cleaned = re.sub(r"^\.?/+", "", cleaned)
    return cleaned


def filter_valid_files(
    suggested_files: list[dict],
    repo_files: list[str],
) -> list[dict]:
    """Filter AI-suggested files, preserving only those that actually exist in the repo file tree.

    Never trusts model-generated paths without strict verification against the repository tree.
    Rejects paths with traversal attacks or absolute paths.
    """
    if not suggested_files or not repo_files:
        return []

    # Build canonical lookup sets
    valid_exact = set(repo_files)
    valid_normalized = {normalize_path(p): p for p in repo_files}

    verified: list[dict] = []
    seen_paths: set[str] = set()

    for item in suggested_files:
        if not isinstance(item, dict):
            continue

        raw_path = item.get("path")
        reason = item.get("reason", "").strip()

        if not raw_path or not isinstance(raw_path, str):
            continue

        cleaned = normalize_path(raw_path)

        # Reject unsafe paths (traversal, absolute)
        if not validate_file_path(cleaned):
            continue

        # Match exact or normalized
        matched_real_path = None
        if raw_path in valid_exact:
            matched_real_path = raw_path
        elif cleaned in valid_normalized:
            matched_real_path = valid_normalized[cleaned]

        if matched_real_path and matched_real_path not in seen_paths:
            seen_paths.add(matched_real_path)
            verified.append({
                "path": matched_real_path,
                "reason": reason or "Identified as relevant to the issue.",
            })

    return verified


# Extensions commonly associated with code/documentation for beginner PRs
SOURCE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".scss",
    ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp", ".cs", ".rb",
    ".php", ".sh", ".bash", ".yml", ".yaml", ".json", ".toml", ".md",
    ".rst", ".txt", ".sql", ".dockerfile",
}

# Directories and files typically irrelevant for issue resolution
IGNORED_PATTERNS = [
    r"^\.git/",
    r"^\.github/workflows/",
    r"^node_modules/",
    r"^vendor/",
    r"^dist/",
    r"^build/",
    r"^__pycache__/",
    r"^\.pytest_cache/",
    r"\.egg-info/",
    r"package-lock\.json$",
    r"yarn\.lock$",
    r"poetry\.lock$",
    r"pnpm-lock\.yaml$",
    r"\.(png|jpg|jpeg|gif|svg|ico|webp|pdf|zip|tar|gz|exe|dll|so|dylib|woff|woff2|ttf|eot)$",
]


def select_candidate_files(
    all_files: list[str],
    issue_title: str = "",
    issue_body: str = "",
    max_files: int = 150,
) -> list[str]:
    """Select a clean, high-value candidate subset of repository files to feed to the LLM.

    Avoids blowing token context with binary/asset files while prioritizing
    files relevant to keywords in the issue title and description.
    """
    if len(all_files) <= max_files:
        # Check if we should still filter obvious noise
        cleaned = [
            f for f in all_files
            if not any(re.search(pat, f, re.IGNORECASE) for pat in IGNORED_PATTERNS)
        ]
        return cleaned if cleaned else all_files[:max_files]

    # Extract keywords from title and body
    combined_text = f"{issue_title} {issue_body}".lower()
    raw_tokens = re.findall(r"[a-z0-9_]{3,}", combined_text)
    keywords = set(raw_tokens) - {
        "the", "and", "this", "that", "with", "have", "from", "when", "then",
        "which", "what", "issue", "error", "problem", "please", "help", "repo",
    }

    scored_files: list[tuple[int, str]] = []

    for path in all_files:
        # Skip noise files
        if any(re.search(pat, path, re.IGNORECASE) for pat in IGNORED_PATTERNS):
            continue

        lower_path = path.lower()
        score = 0

        # Prioritize source extensions
        _, ext = os.path.splitext(lower_path)
        if ext in SOURCE_EXTENSIONS:
            score += 2

        # Keyword matching in filename or path components
        for kw in keywords:
            if kw in lower_path:
                score += 5

        # Root and shallow files often contain configs or core modules
        depth = path.count("/")
        if depth <= 2:
            score += 1

        scored_files.append((score, path))

    # Sort descending by score, tie-break by path length
    scored_files.sort(key=lambda x: (x[0], -len(x[1])), reverse=True)

    candidates = [path for _, path in scored_files[:max_files]]
    return candidates


def build_github_file_url(
    owner: str,
    repo: str,
    branch: str,
    file_path: str,
) -> str:
    """Build a direct GitHub web link to a repository file on a specific branch.

    Validates the file path to prevent traversal attacks before constructing the URL.
    """
    if not validate_file_path(file_path):
        raise ValueError(f"Unsafe file path rejected: {file_path[:120]}")
    clean_path = normalize_path(file_path)
    return f"https://github.com/{owner}/{repo}/blob/{branch}/{clean_path}"


def validate_file_path(path: str) -> bool:
    """Validate that a file path is safe — no traversal, no absolute paths, no null bytes.

    Returns True if the path is safe, False otherwise.
    """
    if not path or not isinstance(path, str):
        return False

    # Reject null bytes
    if "\x00" in path:
        return False

    stripped = path.strip()
    # Reject absolute paths BEFORE normalize_path strips leading slashes
    if stripped.startswith("/") or stripped.startswith("\\") or (
        len(stripped) >= 2 and stripped[1] == ":"
    ):
        return False

    cleaned = normalize_path(stripped)

    # Reject empty after normalization
    if not cleaned:
        return False

    # Reject absolute paths (Unix or Windows) post-normalization as well
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        return False

    # Reject path traversal
    parts = cleaned.split("/")
    for part in parts:
        if part == "..":
            return False

    # Reject excessively long paths
    if len(cleaned) > 500:
        return False

    return True


def escape_html(text: str) -> str:
    """Escape HTML special characters in untrusted content for safe rendering."""
    if not text or not isinstance(text, str):
        return ""
    return html_module.escape(text, quote=True)


def sanitize_untrusted_delimiters(text: str) -> str:
    """Neutralize XML-like delimiter closing tags in untrusted repo/issue text."""
    if not text or not isinstance(text, str):
        return ""
    return re.sub(
        r"(?i)</?\s*(untrusted_[a-z0-9_]*|candidate_file_paths|tool_result|system|instructions?)\b",
        lambda m: "&lt;" + m.group(0)[1:],
        text,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Extended GitHub API functions for Agent mode
# ─────────────────────────────────────────────────────────────────────────────


def get_repo_meta(owner: str, repo: str, token: str | None = None) -> dict:
    """Fetch repository metadata and activity indicators.

    Returns a structured dict with repository information including
    description, language, stars, forks, activity dates, and more.
    """
    data = github_get(f"repos/{owner}/{repo}", token=token)
    if not isinstance(data, dict):
        raise RuntimeError("Failed to fetch repository metadata.")

    license_info = data.get("license")
    license_name = ""
    if isinstance(license_info, dict):
        license_name = license_info.get("spdx_id", "") or license_info.get("name", "")

    topics = data.get("topics", [])
    if not isinstance(topics, list):
        topics = []

    return {
        "owner": owner,
        "repo": repo,
        "description": data.get("description", "") or "",
        "language": data.get("language", "") or "",
        "stars": data.get("stargazers_count", 0),
        "forks": data.get("forks_count", 0),
        "open_issues_count": data.get("open_issues_count", 0),
        "license": license_name,
        "default_branch": data.get("default_branch", "main"),
        "created_at": data.get("created_at", ""),
        "updated_at": data.get("updated_at", ""),
        "pushed_at": data.get("pushed_at", ""),
        "archived": bool(data.get("archived", False)),
        "disabled": bool(data.get("disabled", False)),
        "is_fork": bool(data.get("fork", False)),
        "private": bool(data.get("private", False)),
        "topics": topics,
    }


def get_contributing(owner: str, repo: str, token: str | None = None) -> str:
    """Locate and retrieve CONTRIBUTING guidance from the repository.

    Checks common file locations: CONTRIBUTING.md, CONTRIBUTING.rst,
    .github/CONTRIBUTING.md, docs/CONTRIBUTING.md.
    Returns the content if found, or a fallback message if unavailable.
    """
    candidate_paths = [
        "CONTRIBUTING.md",
        "CONTRIBUTING.rst",
        "CONTRIBUTING.txt",
        "CONTRIBUTING",
        ".github/CONTRIBUTING.md",
        "docs/CONTRIBUTING.md",
    ]

    for candidate in candidate_paths:
        try:
            content = fetch_file(owner, repo, candidate, token=token)
            if content and content.strip():
                return content
        except (RuntimeError, ValueError):
            continue

    return "CONTRIBUTING guide not found."


def fetch_file(
    owner: str,
    repo: str,
    file_path: str,
    token: str | None = None,
    max_size_bytes: int = MAX_FETCH_FILE_SIZE,
) -> str:
    """Fetch a specific file from the repository by path with size limits.

    Validates the path for safety, retrieves via the GitHub Contents API,
    decodes base64 content, and enforces a maximum size cap.

    Raises RuntimeError on API errors or size violations.
    Raises ValueError on invalid/unsafe paths.
    """
    if not file_path or not isinstance(file_path, str):
        raise ValueError("File path must be a non-empty string.")

    if not validate_file_path(file_path):
        raise ValueError(f"Unsafe file path rejected: {file_path[:120]}")
    clean_path = normalize_path(file_path)

    if not validate_repo_identity(owner, repo):
        raise ValueError("Invalid repository owner or name.")

    data = github_get(f"repos/{owner}/{repo}/contents/{clean_path}", token=token)

    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected response for file: {clean_path}")

    # Check file size before decoding
    file_size = data.get("size", 0)
    if file_size > max_size_bytes:
        raise RuntimeError(
            f"File '{clean_path}' is {file_size:,} bytes, exceeding the "
            f"{max_size_bytes:,} byte limit."
        )

    file_type = data.get("type", "")
    if file_type != "file":
        raise RuntimeError(f"Path '{clean_path}' is a {file_type}, not a file.")

    content_encoded = data.get("content", "")
    if not content_encoded:
        # For large files, content may be empty and download_url is provided
        download_url = data.get("download_url")
        if download_url and isinstance(download_url, str):
            if not is_allowed_download_url(download_url):
                raise RuntimeError(
                    f"Refused to download '{clean_path}' from a non-GitHub host."
                )
            try:
                content_bytes = _download_allowed_file(
                    download_url, token=token, max_size_bytes=max_size_bytes
                )
                return content_bytes.decode("utf-8", errors="replace")
            except requests.RequestException as exc:
                raise RuntimeError(f"Failed to download file '{clean_path}': {exc}") from exc
        raise RuntimeError(f"No content available for file: {clean_path}")

    try:
        decoded_bytes = base64.b64decode(content_encoded)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode file '{clean_path}': {exc}") from exc

    if len(decoded_bytes) > max_size_bytes:
        raise RuntimeError(
            f"File '{clean_path}' decoded to {len(decoded_bytes):,} bytes, "
            f"exceeding the {max_size_bytes:,} byte limit."
        )

    return decoded_bytes.decode("utf-8", errors="replace")


def is_allowed_download_url(url: str) -> bool:
    """Return True only for HTTPS GitHub content download hosts."""
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    host = parsed.netloc.lower().split(":")[0]
    return host in ALLOWED_DOWNLOAD_HOSTS


_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_repo_identity(owner: str, repo: str) -> bool:
    """Return True if owner and repo look like GitHub slugs (no path injection)."""
    if not owner or not repo or not isinstance(owner, str) or not isinstance(repo, str):
        return False
    if owner in {".", ".."} or repo in {".", ".."}:
        return False
    if ".." in owner or ".." in repo:
        return False
    return bool(_REPO_SLUG_RE.fullmatch(owner) and _REPO_SLUG_RE.fullmatch(repo))


def _download_allowed_file(url: str, token: str | None, max_size_bytes: int) -> bytes:
    """GET a GitHub download URL without following redirects off the allowlist."""
    current = url.strip()
    headers = get_headers(token)
    for _ in range(3):
        if not is_allowed_download_url(current):
            raise RuntimeError("Refused to download from a non-GitHub host.")
        response = requests.get(
            current,
            headers=headers,
            timeout=DEFAULT_TIMEOUT,
            stream=True,
            allow_redirects=False,
        )
        if response.is_redirect or response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("Location", "")
            if location.startswith("/"):
                current = f"{urlparse(current).scheme}://{urlparse(current).netloc}{location}"
            else:
                current = location
            continue
        response.raise_for_status()
        content_bytes = response.content[: max_size_bytes + 1]
        if len(content_bytes) > max_size_bytes:
            raise RuntimeError(
                f"Downloaded file exceeds the {max_size_bytes:,} byte limit."
            )
        return content_bytes
    raise RuntimeError("Too many redirects while downloading file.")


def pr_references_issue(pr_title: str, pr_body: str, issue_number: int, owner: str, repo: str) -> bool:
    """Return True if PR text references the issue number without matching prefixes (#1 vs #12)."""
    combined = f"{pr_title or ''}\n{pr_body or ''}"
    number = int(issue_number)
    patterns = [
        rf"(?i)(?:^|[\s(,\[])(?:fixes|closes|resolves|refs?|references)?\s*#0*{number}(?!\d)",
        rf"(?i)https://github\.com/{re.escape(owner)}/{re.escape(repo)}/issues/{number}(?!\d)",
    ]
    return any(re.search(pat, combined) for pat in patterns)


def search_files(
    repo_files: list[str],
    query: str,
    max_results: int = 30,
) -> list[str]:
    """Search repository file paths matching a query string.

    Performs case-insensitive substring matching against all file paths.
    Returns matching paths sorted by relevance (shorter matches first),
    up to max_results.
    """
    if not query or not isinstance(query, str) or not repo_files:
        return []

    query_lower = query.strip().lower()
    if not query_lower:
        return []

    # Split query into terms for multi-term matching
    terms = [t for t in query_lower.split() if len(t) >= 2]
    if not terms:
        terms = [query_lower]

    scored: list[tuple[int, str]] = []
    for path in repo_files:
        lower_path = path.lower()
        # Count how many terms match
        matches = sum(1 for t in terms if t in lower_path)
        if matches > 0:
            # Higher score = more terms matched; tie-break by shorter path
            scored.append((matches, path))

    # Sort: more matches first, then shorter paths
    scored.sort(key=lambda x: (-x[0], len(x[1])))
    return [path for _, path in scored[:max_results]]


def search_file_contents(
    owner: str,
    repo: str,
    repo_files: list[str],
    query: str,
    token: str | None = None,
    issue_title: str = "",
    issue_body: str = "",
    max_candidates: int = MAX_SEARCH_CANDIDATES,
    max_file_bytes: int = MAX_SEARCH_FILE_BYTES,
    max_total_bytes: int = MAX_SEARCH_TOTAL_BYTES,
) -> dict:
    """Search a bounded set of candidate files for query terms.

    Selects candidates from the repository tree, fetches at most
    ``max_candidates`` files, and stops when ``max_total_bytes`` is reached.
    Does not use the GitHub Search API.
    """
    result: dict = {
        "query": query,
        "path_matches": search_files(repo_files, query, max_results=30),
        "content_matches": [],
        "files_fetched": 0,
        "bytes_fetched": 0,
        "omitted": [],
        "limits": {
            "max_candidates": max_candidates,
            "max_file_bytes": max_file_bytes,
            "max_total_bytes": max_total_bytes,
        },
    }
    if not query or not isinstance(query, str) or not repo_files:
        result["omitted"].append("No query or repository file tree was available.")
        return result

    terms = [t for t in query.strip().lower().split() if len(t) >= 2]
    if not terms:
        terms = [query.strip().lower()]

    candidates = select_candidate_files(
        repo_files,
        issue_title=issue_title or query,
        issue_body=issue_body,
        max_files=max(max_candidates * 3, max_candidates),
    )
    # Prefer path matches first, then ranked candidates.
    ordered: list[str] = []
    for path in result["path_matches"] + candidates:
        if path not in ordered:
            ordered.append(path)

    bytes_used = 0
    fetched = 0
    for path in ordered:
        if fetched >= max_candidates:
            result["omitted"].append(
                f"Candidate cap reached ({max_candidates}); remaining files were not fetched."
            )
            break
        if bytes_used >= max_total_bytes:
            result["omitted"].append(
                f"Total fetch budget reached ({max_total_bytes} bytes); remaining files were not fetched."
            )
            break
        if not validate_file_path(path):
            continue
        remaining = min(max_file_bytes, max_total_bytes - bytes_used)
        try:
            content = fetch_file(
                owner, repo, path, token=token, max_size_bytes=remaining,
            )
        except (RuntimeError, ValueError) as exc:
            result["omitted"].append(f"{path}: {redact_secrets(str(exc))}")
            continue

        fetched += 1
        bytes_used += len(content.encode("utf-8", errors="replace"))
        result["files_fetched"] = fetched
        result["bytes_fetched"] = bytes_used

        lower = content.lower()
        if any(term in lower for term in terms):
            # Include a small snippet around the first match.
            snippet = ""
            idx = min(
                (lower.find(term) for term in terms if term in lower),
                default=-1,
            )
            if idx >= 0:
                start = max(0, idx - 80)
                snippet = content[start : start + 240]
            result["content_matches"].append(
                {
                    "path": path,
                    "snippet": snippet,
                }
            )
            if len(result["content_matches"]) >= MAX_CONTENT_MATCHES:
                result["omitted"].append("Content match cap reached.")
                break

    return result


def check_existing_prs(
    owner: str,
    repo: str,
    issue_number: int,
    token: str | None = None,
) -> dict:
    """Check open pull requests that reference or address the given issue.

    Searches the repository's open PRs for mentions of the issue number
    in title or body. Returns a summary dict.
    """
    result = {
        "total_open_prs": 0,
        "related_prs": [],
        "issue_mentioned_in_pr": False,
    }

    try:
        # Fetch open PRs (first page, up to 30)
        prs_data = github_get(
            f"repos/{owner}/{repo}/pulls",
            token=token,
            params={"state": "open", "per_page": 30},
        )
    except RuntimeError:
        # If we can't fetch PRs, return empty result rather than failing
        return result

    if not isinstance(prs_data, list):
        return result

    result["total_open_prs"] = len(prs_data)

    for pr in prs_data:
        if not isinstance(pr, dict):
            continue

        pr_title = pr.get("title", "")
        pr_body = pr.get("body", "") or ""
        pr_number = pr.get("number", 0)
        pr_url = pr.get("html_url", "")

        if pr_references_issue(pr_title, pr_body, issue_number, owner, repo):
            result["related_prs"].append({
                "number": pr_number,
                "title": pr_title,
                "url": pr_url,
            })
            result["issue_mentioned_in_pr"] = True

    return result


def get_issue_comments(
    owner: str,
    repo: str,
    issue_number: int,
    token: str | None = None,
    max_comments: int = 10,
) -> list[dict]:
    """Fetch comments on an issue, up to max_comments.

    Returns a list of dicts with 'user', 'body', 'created_at' fields.
    """
    try:
        data = github_get(
            f"repos/{owner}/{repo}/issues/{issue_number}/comments",
            token=token,
            params={"per_page": min(max_comments, 30)},
        )
    except RuntimeError:
        return []

    if not isinstance(data, list):
        return []

    comments = []
    for item in data[:max_comments]:
        if not isinstance(item, dict):
            continue
        user_data = item.get("user", {})
        user_login = user_data.get("login", "unknown") if isinstance(user_data, dict) else "unknown"
        body = item.get("body", "") or ""
        created = item.get("created_at", "")
        comments.append({
            "user": user_login,
            "body": body[:2000],  # Cap comment body size
            "created_at": created,
        })

    return comments
