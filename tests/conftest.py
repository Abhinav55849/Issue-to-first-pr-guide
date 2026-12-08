import os
import sys

import pytest

# Ensure the project root directory is on the python search path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import github_utils


@pytest.fixture(autouse=True)
def _clear_github_cache():
    """Keep GitHub response/ETag cache isolated across unit tests."""
    github_utils.clear_response_cache()
    yield
    github_utils.clear_response_cache()
