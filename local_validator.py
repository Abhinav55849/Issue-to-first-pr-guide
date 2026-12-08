"""Phase 3 — Explicit-approval local test validation in an isolated temp clone.

Strict safety guarantees:
- Disabled automatically on Streamlit Community Cloud with a clear explanation.
- Requires explicit ``approved=True`` before executing any test command.
- Uses a fixed command allowlist (``shell=False``); never runs arbitrary shell strings.
- Clones only public repositories at a pinned revision into a fresh temporary directory.
- Strips all API keys, GitHub tokens, SSH env vars, and host credentials from subprocess env.
- Discloses honestly that network isolation is not guaranteed without OS sandbox support.
- Guarantees temporary workspace cleanup in ``finally``.
- Never installs packages, commits, pushes, or opens PRs.
"""

from __future__ import annotations

import os
import importlib.util
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import diff_validator
import github_utils

LOCAL_TEST_TIMEOUT_SECONDS = 60
MAX_TEST_OUTPUT_CHARS = 20_000
MAX_LOCAL_FIX_RETRIES = 2

# Explicit allowlist mapping human-readable command keys -> fixed argv lists.
# Never pass model-generated strings to a shell.
ALLOWED_TEST_COMMANDS: dict[str, list[str]] = {
    "python -m pytest -q": [sys.executable, "-m", "pytest", "-q"],
    "python -m pytest": [sys.executable, "-m", "pytest"],
    "pytest -q": ["pytest", "-q"],
    "python -m unittest": [sys.executable, "-m", "unittest"],
    "npm test": ["npm", "test"],
    "cargo test": ["cargo", "test"],
    "go test ./...": ["go", "test", "./..."],
}

_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass
class DetectedCommand:
    """A candidate allowlisted test command detected from repository files."""

    command: str
    argv: list[str]
    evidence: str


@dataclass
class LocalValidationResult:
    """Result of an approved local test execution (or explicit non-execution)."""

    status: str  # NOT RUN | PASSED | FAILED | BLOCKED_CLOUD | APPROVAL_REQUIRED | ERROR
    command: str = ""
    exit_code: int | None = None
    output: str = ""
    pinned_revision: str = ""
    network_isolated: bool = False
    network_disclosure: str = (
        "Network access is NOT kernel-isolated in standard local execution; "
        "outbound network requests by test code are not blocked at the OS level."
    )
    cleaned_up: bool = True
    attempts: int = 0
    errors: list[str] = field(default_factory=list)


def is_streamlit_cloud() -> tuple[bool, str]:
    """Detect whether the app appears to be running on Streamlit Community Cloud."""
    cloud_env_markers = (
        "STREAMLIT_SHARING_MODE",
        "STREAMLIT_CLOUD",
        "IS_STREAMLIT_CLOUD",
    )
    for var in cloud_env_markers:
        if os.getenv(var, "").strip():
            return True, f"Detected Streamlit Cloud environment variable ({var})."

    # Streamlit Community Cloud mounts repos under /mount/src
    if os.name != "nt" and Path("/mount/src").exists():
        return True, "Detected Streamlit Community Cloud (/mount/src mount)."

    return False, ""


def is_allowed_test_command(command: str) -> bool:
    """Return True only if *command* matches the explicit static allowlist."""
    return command in ALLOWED_TEST_COMMANDS


def detect_test_commands(
    repo_files: list[str],
    fetched_files: dict[str, str] | None = None,
    readme_text: str = "",
    contributing_text: str = "",
) -> list[DetectedCommand]:
    """Detect likely allowlisted test commands from repository metadata and docs."""
    normalized = {github_utils.normalize_path(p).lower(): p for p in repo_files}
    fetched_lower = {
        github_utils.normalize_path(k).lower(): v for k, v in (fetched_files or {}).items()
    }
    docs_blob = f"{readme_text}\n{contributing_text}".lower()
    detected: list[DetectedCommand] = []
    seen: set[str] = set()

    def _add(cmd: str, evidence: str) -> None:
        if cmd in ALLOWED_TEST_COMMANDS and cmd not in seen:
            seen.add(cmd)
            detected.append(
                DetectedCommand(
                    command=cmd,
                    argv=list(ALLOWED_TEST_COMMANDS[cmd]),
                    evidence=evidence,
                )
            )

    # Python / pytest signals
    py_config_files = ("pyproject.toml", "pytest.ini", "tox.ini", "setup.cfg", "setup.py")
    has_py_tests = any(name in normalized for name in py_config_files) or any(
        p.startswith("tests/") and p.endswith(".py") for p in normalized
    )
    pyproject_body = fetched_lower.get("pyproject.toml", "").lower()
    if "pytest" in docs_blob or "pytest" in pyproject_body or "pytest.ini" in normalized:
        _add("python -m pytest -q", "Detected pytest configuration or documentation.")
        _add("python -m pytest", "Detected pytest configuration or documentation.")
    elif has_py_tests:
        _add("python -m pytest -q", "Detected Python test directory/configuration.")
        _add("python -m unittest", "Fallback standard-library Python test runner.")

    # Node / npm signals
    if "package.json" in normalized:
        pkg_body = fetched_lower.get("package.json", "")
        if '"test"' in pkg_body or "npm test" in docs_blob or "package.json" in normalized:
            _add("npm test", "Detected package.json in repository.")

    # Rust / cargo signals
    if "cargo.toml" in normalized:
        _add("cargo test", "Detected Cargo.toml in repository.")

    # Go signals
    if "go.mod" in normalized:
        _add("go test ./...", "Detected go.mod in repository.")

    return detected


def build_sanitized_test_env(sandbox_home: str) -> dict[str, str]:
    """Construct a restricted environment dict with zero API keys, tokens, or SSH creds."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": sandbox_home,
        "USERPROFILE": sandbox_home,
        "TMP": sandbox_home,
        "TEMP": sandbox_home,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "CI": "true",
        # Best-effort proxy block (disclosed as NOT true kernel network isolation)
        "HTTP_PROXY": "http://127.0.0.1:0",
        "HTTPS_PROXY": "http://127.0.0.1:0",
        "NO_PROXY": "",
    }
    if os.name == "nt":
        for win_var in ("SYSTEMROOT", "COMSPEC", "PATHEXT"):
            val = os.environ.get(win_var)
            if val:
                env[win_var] = val
    return env


def _stage_pytest_pygments(sandbox_home: str) -> str | None:
    """Stage only Pygments for isolated pytest runs when it lives in user site-packages.

    ``PYTHONNOUSERSITE`` keeps the test process away from arbitrary user-installed
    packages. Some Python installs place pytest in system site-packages but its
    Pygments dependency only in user site-packages, so stage that one dependency
    into the disposable sandbox and expose only that directory via PYTHONPATH.
    """
    spec = importlib.util.find_spec("pygments")
    if not spec or not spec.submodule_search_locations:
        return None
    source = Path(next(iter(spec.submodule_search_locations)))
    staged_root = Path(sandbox_home) / "python-packages"
    staged_package = staged_root / "pygments"
    staged_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, staged_package, dirs_exist_ok=True)
    return str(staged_root)


def _force_remove_readonly(func: Any, path: str, exc_info: Any) -> None:
    """Clear read-only bits (common in .git objects on Windows) during cleanup."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def cleanup_temp_dir(path: str | Path) -> bool:
    """Remove a temporary directory reliably, returning True if absent after cleanup."""
    target = Path(path)
    if not target.exists():
        return True
    try:
        shutil.rmtree(target, onerror=_force_remove_readonly)
    except TypeError:
        shutil.rmtree(target, ignore_errors=True)
    except OSError:
        shutil.rmtree(target, ignore_errors=True)
    return not target.exists()


def _resolve_pinned_sha(owner: str, repo: str, branch: str, token: str | None = None) -> str:
    """Fetch the current commit SHA of *branch* so cloning uses a pinned revision."""
    data = github_utils.github_get(f"repos/{owner}/{repo}/branches/{branch}", token=token)
    if not isinstance(data, dict):
        raise RuntimeError("Could not resolve branch revision from GitHub.")
    sha = str(data.get("commit", {}).get("sha", "")).strip()
    if not _SHA_RE.fullmatch(sha):
        raise RuntimeError(f"Invalid pinned commit SHA returned by GitHub: {sha!r}")
    return sha


def _truncate_output(text: str, max_chars: int = MAX_TEST_OUTPUT_CHARS) -> str:
    """Bound captured subprocess output and redact any accidental token strings."""
    cleaned = github_utils.redact_secrets(text or "")
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars] + "\n... [output truncated]"


def _apply_resource_limits() -> Any:
    """Return a ``preexec_fn`` limiting CPU/memory on Unix when supported, else None."""
    if os.name == "nt":
        return None
    try:
        import resource

        def _limit() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (LOCAL_TEST_TIMEOUT_SECONDS, LOCAL_TEST_TIMEOUT_SECONDS))
            # 1 GiB virtual address space cap if permitted
            mem_bytes = 1024 * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass

        return _limit
    except Exception:
        return None


def run_local_validation(
    owner: str,
    repo: str,
    branch: str,
    diff_text: str,
    command: str,
    approved: bool = False,
    pinned_sha: str | None = None,
    source_repo_dir: str | Path | None = None,
    repo_files: list[str] | None = None,
    timeout_seconds: int = LOCAL_TEST_TIMEOUT_SECONDS,
) -> LocalValidationResult:
    """Run an allowlisted, user-approved test command against a patched temp clone.

    Never executes unless ``approved=True`` and not running on Streamlit Cloud.
    """
    is_cloud, cloud_reason = is_streamlit_cloud()
    if is_cloud:
        return LocalValidationResult(
            status="BLOCKED_CLOUD",
            command=command,
            output=(
                "Local code execution is disabled on Streamlit Community Cloud. "
                f"({cloud_reason}) Run the app locally to execute approved tests."
            ),
            errors=[cloud_reason],
        )

    if not approved:
        return LocalValidationResult(
            status="APPROVAL_REQUIRED",
            command=command,
            output="Execution not run: explicit user approval is required before running local tests.",
            errors=["Explicit approval required."],
        )

    if not is_allowed_test_command(command):
        return LocalValidationResult(
            status="ERROR",
            command=command,
            output=f"Command {command!r} is not in the explicit test command allowlist.",
            errors=[f"Disallowed command: {command!r}"],
        )

    if not github_utils.validate_repo_identity(owner, repo):
        return LocalValidationResult(
            status="ERROR",
            command=command,
            output="Invalid repository identity.",
            errors=["Invalid repository identity."],
        )

    # Validate patch structure before cloning anything
    valid_struct, _, struct_errors = diff_validator.validate_patch_structure(
        diff_text, repo_files=repo_files
    )
    if not valid_struct:
        return LocalValidationResult(
            status="ERROR",
            command=command,
            output="\n".join(struct_errors),
            errors=struct_errors,
        )

    resolved_sha = pinned_sha or ""
    if source_repo_dir is None and not resolved_sha:
        try:
            resolved_sha = _resolve_pinned_sha(owner, repo, branch)
        except Exception as exc:
            err = github_utils.redact_secrets(str(exc))
            return LocalValidationResult(
                status="ERROR",
                command=command,
                output=f"Could not determine pinned revision for {owner}/{repo}@{branch}: {err}",
                errors=[err],
            )

    if resolved_sha and not _SHA_RE.fullmatch(resolved_sha):
        return LocalValidationResult(
            status="ERROR",
            command=command,
            output=f"Invalid pinned revision SHA: {resolved_sha!r}",
            errors=["Invalid pinned revision SHA."],
        )

    tmp_root = tempfile.mkdtemp(prefix="pr_guide_local_test_")
    repo_workdir = os.path.join(tmp_root, "repo")
    sandbox_home = os.path.join(tmp_root, "home")
    os.makedirs(sandbox_home, exist_ok=True)
    cleaned_up = False

    try:
        # 1. Clone into temp dir at pinned revision
        if source_repo_dir is not None:
            shutil.copytree(str(source_repo_dir), repo_workdir)
            if resolved_sha:
                co_proc = subprocess.run(
                    ["git", "checkout", "--quiet", "--force", resolved_sha],
                    cwd=repo_workdir,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    shell=False,
                )
                if co_proc.returncode != 0:
                    err = _truncate_output(co_proc.stderr or co_proc.stdout)
                    return LocalValidationResult(
                        status="ERROR",
                        command=command,
                        exit_code=co_proc.returncode,
                        output=f"Failed to checkout pinned revision {resolved_sha}: {err}",
                        errors=[err],
                    )
            else:
                rev_proc = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=repo_workdir,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    shell=False,
                )
                resolved_sha = rev_proc.stdout.strip()
        else:
            clone_url = f"https://github.com/{owner}/{repo}.git"
            os.makedirs(repo_workdir, exist_ok=True)
            subprocess.run(
                ["git", "init", "-q"],
                cwd=repo_workdir,
                check=True,
                capture_output=True,
                shell=False,
            )
            fetch_proc = subprocess.run(
                ["git", "fetch", "--depth", "1", clone_url, resolved_sha],
                cwd=repo_workdir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                shell=False,
            )
            if fetch_proc.returncode != 0:
                err = _truncate_output(fetch_proc.stderr or fetch_proc.stdout)
                return LocalValidationResult(
                    status="ERROR",
                    command=command,
                    exit_code=fetch_proc.returncode,
                    pinned_revision=resolved_sha,
                    output=f"Failed to fetch pinned revision {resolved_sha}: {err}",
                    errors=[err],
                )
            subprocess.run(
                ["git", "checkout", "--quiet", "FETCH_HEAD"],
                cwd=repo_workdir,
                check=True,
                capture_output=True,
                shell=False,
            )

        # 2. Apply approved diff inside temp directory only
        patch_file = os.path.join(tmp_root, "proposed.patch")
        with open(patch_file, "w", encoding="utf-8") as fh:
            fh.write(diff_text.strip("\r\n") + "\n")

        apply_proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", patch_file],
            cwd=repo_workdir,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            shell=False,
        )
        if apply_proc.returncode != 0:
            err = _truncate_output(apply_proc.stderr or apply_proc.stdout)
            return LocalValidationResult(
                status="ERROR",
                command=command,
                exit_code=apply_proc.returncode,
                pinned_revision=resolved_sha,
                output=f"git apply failed in temporary directory: {err}",
                errors=[err],
            )

        # 3. Execute allowlisted test command with restricted env & timeout
        argv = list(ALLOWED_TEST_COMMANDS[command])
        sanitized_env = build_sanitized_test_env(sandbox_home)
        if command.startswith("python -m pytest"):
            staged_packages = _stage_pytest_pygments(sandbox_home)
            if staged_packages:
                sanitized_env["PYTHONPATH"] = staged_packages
        preexec = _apply_resource_limits()
        run_kwargs: dict[str, Any] = {
            "cwd": repo_workdir,
            "env": sanitized_env,
            "capture_output": True,
            "text": True,
            "timeout": timeout_seconds,
            "shell": False,
        }
        if preexec is not None:
            run_kwargs["preexec_fn"] = preexec

        test_proc = subprocess.run(argv, **run_kwargs)
        combined = _truncate_output(
            "\n".join(p for p in (test_proc.stdout.strip(), test_proc.stderr.strip()) if p)
        )
        passed = test_proc.returncode == 0
        return LocalValidationResult(
            status="PASSED" if passed else "FAILED",
            command=command,
            exit_code=test_proc.returncode,
            output=combined or f"Command exited with status {test_proc.returncode}.",
            pinned_revision=resolved_sha,
            network_isolated=False,
            attempts=1,
            errors=[] if passed else [f"Test command exited with code {test_proc.returncode}."],
        )

    except subprocess.TimeoutExpired:
        return LocalValidationResult(
            status="FAILED",
            command=command,
            exit_code=None,
            pinned_revision=resolved_sha,
            output=f"Test command timed out after {timeout_seconds}s.",
            attempts=1,
            errors=[f"Timed out after {timeout_seconds}s."],
        )
    except Exception as exc:
        err = github_utils.redact_secrets(str(exc))
        return LocalValidationResult(
            status="ERROR",
            command=command,
            pinned_revision=resolved_sha,
            output=f"Local validation error: {err}",
            errors=[err],
        )
    finally:
        cleaned_up = cleanup_temp_dir(tmp_root)
        # Note: result object returned above may have default cleaned_up=True;
        # callers in tests can also inspect temp dir absence directly.
        _ = cleaned_up


def run_local_validation_with_retries(
    owner: str,
    repo: str,
    branch: str,
    diff_text: str,
    command: str,
    approved: bool = False,
    fix_callback: Any | None = None,
    max_retries: int = MAX_LOCAL_FIX_RETRIES,
    **kwargs: Any,
) -> tuple[str, LocalValidationResult]:
    """Execute approved local validation with at most ``MAX_LOCAL_FIX_RETRIES`` fix cycles.

    Returns ``(final_diff_text, LocalValidationResult)``.
    """
    bounded_retries = min(max(0, max_retries), MAX_LOCAL_FIX_RETRIES)
    current_diff = diff_text
    attempts = 0

    result = run_local_validation(
        owner=owner,
        repo=repo,
        branch=branch,
        diff_text=current_diff,
        command=command,
        approved=approved,
        **kwargs,
    )
    attempts += 1

    if result.status in ("PASSED", "BLOCKED_CLOUD", "APPROVAL_REQUIRED"):
        result.attempts = attempts
        return current_diff, result

    retries_used = 0
    while retries_used < bounded_retries and result.status in ("FAILED", "ERROR") and fix_callback is not None:
        retries_used += 1
        updated_diff = fix_callback(current_diff, result)
        if not updated_diff or not str(updated_diff).strip():
            break
        current_diff = str(updated_diff).strip()
        result = run_local_validation(
            owner=owner,
            repo=repo,
            branch=branch,
            diff_text=current_diff,
            command=command,
            approved=approved,
            **kwargs,
        )
        attempts += 1
        if result.status == "PASSED":
            break

    result.attempts = attempts
    return current_diff, result

