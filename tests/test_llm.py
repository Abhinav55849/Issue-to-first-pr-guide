"""Unit tests for Gemma AI integration, prompt construction, and response validation."""

import json
from unittest.mock import MagicMock, patch

import pytest

from llm import (
    DEFAULT_GEMMA_MODEL,
    build_guide_prompt,
    extract_json_str,
    generate_contribution_guide,
    get_api_key,
    get_configured_model,
    get_gemma_client,
    generate_content_with_fallback,
    parse_and_validate_response,
    verify_model_availability,
)


def test_get_api_key_missing(monkeypatch):
    """Test that missing GEMMA_API_KEY raises a descriptive ValueError."""
    monkeypatch.delenv("GEMMA_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Gemma API key is not configured"):
        get_api_key(None)


def test_get_api_key_from_env(monkeypatch):
    """Test retrieving API key from environment variable."""
    monkeypatch.setenv("GEMMA_API_KEY", "test-gemma-key-12345")
    assert get_api_key(None) == "test-gemma-key-12345"


def test_get_api_key_from_arg():
    """Test retrieving API key passed directly as argument."""
    assert get_api_key("custom-key-789") == "custom-key-789"


def test_get_configured_model(monkeypatch):
    """Test model configuration resolution."""
    monkeypatch.delenv("GEMMA_MODEL", raising=False)
    assert get_configured_model(None) == DEFAULT_GEMMA_MODEL
    assert get_configured_model("gemma-2-27b-it") == "gemma-2-27b-it"

    monkeypatch.setenv("GEMMA_MODEL", "custom-gemma")
    assert get_configured_model(None) == "custom-gemma"


def test_build_guide_prompt_sanitization():
    """Test prompt construction includes isolated untrusted sections and candidate files."""
    issue_data = {
        "owner": "owner",
        "repo": "repo",
        "number": 99,
        "title": "Fix crash on null input",
        "body": "When input is null, it throws NullPointerException.",
        "state": "open",
        "labels": ["bug", "help wanted"],
    }
    readme = "# My Project\nUseful docs"
    candidates = ["src/core.py", "src/parser.py", "tests/test_core.py"]

    prompt = build_guide_prompt(issue_data, readme, candidates)

    assert "<untrusted_issue_data>" in prompt
    assert "</untrusted_issue_data>" in prompt
    assert "Issue #99: Fix crash on null input" in prompt
    assert "When input is null, it throws NullPointerException." in prompt
    assert "<untrusted_readme>" in prompt
    assert "<candidate_file_paths>" in prompt
    assert "- src/core.py" in prompt
    assert "- src/parser.py" in prompt


def test_extract_json_str_variations():
    """Test JSON string extraction from raw text and markdown fences."""
    # Plain JSON
    plain = '{"key": "value"}'
    assert extract_json_str(plain) == plain

    # Inside ```json block
    with_fence = 'Here is the guide:\n```json\n{"key": "value"}\n```\nHope it helps!'
    assert extract_json_str(with_fence) == '{"key": "value"}'

    # Inside ``` block without json specifier
    with_fence_no_lang = '```\n{"key": "value"}\n```'
    assert extract_json_str(with_fence_no_lang) == '{"key": "value"}'

    # With surrounding commentary and no backticks
    commentary = 'Certainly! The answer is: {"key": "value"} - thank you!'
    assert extract_json_str(commentary) == '{"key": "value"}'


def test_parse_and_validate_response_valid():
    """Test successful parsing and validation of a compliant model response."""
    raw_payload = {
        "summary": "This issue is about handling null values gracefully in the parser.",
        "likely_files": [
            {"path": "src/parser.py", "reason": "Contains parse_input where null check is missing"},
            {"path": "tests/test_parser.py", "reason": "Add test case for null input"},
        ],
        "steps": [
            "Fork and clone repository",
            "Reproduce null input crash in tests/test_parser.py",
            "Add if val is None guard in src/parser.py",
            "Run test suite",
        ],
        "pr_title": "fix(parser): prevent crash on null input",
        "pr_description": "## Problem\nNull inputs caused crash.\n\n## Solution\nAdded check.",
    }

    result = parse_and_validate_response(json.dumps(raw_payload))

    assert result["summary"] == raw_payload["summary"]
    assert len(result["likely_files"]) == 2
    assert result["likely_files"][0]["path"] == "src/parser.py"
    assert len(result["steps"]) == 4
    assert result["pr_title"] == "fix(parser): prevent crash on null input"
    assert "## Problem" in result["pr_description"]


def test_parse_and_validate_response_empty():
    """Test that empty or whitespace responses raise ValueError."""
    with pytest.raises(ValueError, match="empty or blank response"):
        parse_and_validate_response("")

    with pytest.raises(ValueError, match="empty or blank response"):
        parse_and_validate_response("   \n\t  ")


def test_parse_and_validate_response_malformed_json():
    """Test that malformed JSON raises ValueError."""
    with pytest.raises(ValueError, match="Failed to parse model response as JSON"):
        parse_and_validate_response("{broken: json, missing quotes}")


def test_parse_and_validate_response_missing_fields():
    """Test that missing required fields raise ValueError."""
    incomplete = {
        "summary": "Some summary",
        # missing likely_files, steps, pr_title, pr_description
    }
    with pytest.raises(ValueError, match="missing required fields"):
        parse_and_validate_response(json.dumps(incomplete))


def test_parse_and_validate_response_empty_steps():
    """Test that an empty steps list is rejected."""
    bad_steps = {
        "summary": "Some summary",
        "likely_files": [],
        "steps": [],
        "pr_title": "fix: some bug",
        "pr_description": "some desc",
    }
    with pytest.raises(ValueError, match="must be a non-empty list"):
        parse_and_validate_response(json.dumps(bad_steps))


def test_verify_model_availability_success():
    """Test successful model verification."""
    mock_client = MagicMock()
    mock_model = MagicMock()
    mock_model.name = "models/gemma-2-9b-it"
    mock_client.models.get.return_value = mock_model

    is_avail, msg = verify_model_availability(mock_client, "gemma-2-9b-it")
    assert is_avail is True
    assert "verified and ready" in msg


def test_verify_model_availability_not_found():
    """Test model verification when model is unavailable."""
    mock_client = MagicMock()
    mock_client.models.get.side_effect = Exception("404 Model not_found")

    is_avail, msg = verify_model_availability(mock_client, "nonexistent-model")
    assert is_avail is False
    assert "was not found" in msg


def test_verify_model_availability_permission_denied():
    """Test model verification with permission denied."""
    mock_client = MagicMock()
    mock_client.models.get.side_effect = Exception("403 Permission_denied")

    is_avail, msg = verify_model_availability(mock_client, "restricted-model")
    assert is_avail is False
    assert "Access denied" in msg


@patch("llm.get_gemma_client")
def test_generate_contribution_guide_success(mock_get_client):
    """Test end-to-end generate_contribution_guide with mock client response."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = json.dumps({
        "summary": "Fix broken query validation.",
        "likely_files": [{"path": "src/query.py", "reason": "Logic error in validation"}],
        "steps": ["Step 1: Check query.py", "Step 2: Run pytest"],
        "pr_title": "fix: query validation logic",
        "pr_description": "Fixes query validation bug.",
    })
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client

    issue_data = {
        "owner": "owner",
        "repo": "repo",
        "number": 1,
        "title": "Bug",
        "body": "Crash",
        "state": "open",
        "labels": [],
    }

    result = generate_contribution_guide(
        issue_data,
        "README",
        ["src/query.py"],
        api_key="valid-mock-key",
    )

    assert result["summary"] == "Fix broken query validation."
    assert result["pr_title"] == "fix: query validation logic"
    assert len(result["likely_files"]) == 1


@patch("llm.get_gemma_client")
def test_generate_contribution_guide_quota_error(mock_get_client):
    """Test error handling when quota limit is hit."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = Exception("429 ResourceExhausted quota exceeded")
    mock_get_client.return_value = mock_client

    issue_data = {"owner": "owner", "repo": "repo", "number": 1, "title": "t", "body": "b"}

    with pytest.raises(RuntimeError, match="rate limit or quota exceeded"):
        generate_contribution_guide(issue_data, "README", ["src/a.py"], api_key="test-key")


@patch("llm.get_gemma_client")
def test_generate_contribution_guide_empty_response(mock_get_client):
    """Test handling when model returns an empty text response."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = None
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client

    issue_data = {"owner": "owner", "repo": "repo", "number": 1, "title": "t", "body": "b"}

    with pytest.raises(RuntimeError, match="empty response"):
        generate_contribution_guide(issue_data, "README", ["src/a.py"], api_key="test-key")


@pytest.mark.parametrize("status, message, expected", [
    (503, "Service unavailable", "temporarily unavailable"),
    (429, "Too many requests", "rate limit or quota exceeded"),
    (504, "deadline exceeded", "timed out"),
])
def test_transient_errors_retry_with_limit_and_friendly_error(monkeypatch, status, message, expected):
    import llm

    monkeypatch.delenv("GEMMA_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda _delay: None)
    client = MagicMock()
    error = Exception(message)
    error.status_code = status
    client.models.generate_content.side_effect = error
    with pytest.raises(RuntimeError, match=expected):
        generate_content_with_fallback(client, "primary", contents="x")
    assert client.models.generate_content.call_count == llm.MAX_TRANSIENT_RETRIES + 1


def test_invalid_key_is_not_retried(monkeypatch):
    import llm

    monkeypatch.delenv("GEMMA_FALLBACK_MODEL", raising=False)
    client = MagicMock()
    error = Exception("invalid api key")
    error.status_code = 401
    client.models.generate_content.side_effect = error
    with pytest.raises(RuntimeError, match="authentication failed"):
        generate_content_with_fallback(client, "primary", contents="x")
    client.models.generate_content.assert_called_once()


def test_retry_after_header_is_respected(monkeypatch):
    import llm

    monkeypatch.delenv("GEMMA_FALLBACK_MODEL", raising=False)
    delays = []
    monkeypatch.setattr(llm.time, "sleep", delays.append)
    client = MagicMock()
    response = MagicMock()
    response.headers = {"Retry-After": "3"}
    error = Exception("503 unavailable")
    error.status_code = 503
    error.response = response
    client.models.generate_content.side_effect = [error, MagicMock(text="ok")]
    result, model = generate_content_with_fallback(client, "primary", contents="x")
    assert result.text == "ok"
    assert model == "primary"
    assert delays == [3.0]


def test_fallback_only_uses_explicit_configured_model(monkeypatch):
    import llm

    monkeypatch.setenv("GEMMA_FALLBACK_MODEL", "approved-fallback")
    monkeypatch.setattr(llm.time, "sleep", lambda _delay: None)
    client = MagicMock()
    unavailable = Exception("503 unavailable")
    unavailable.status_code = 503
    client.models.generate_content.side_effect = [unavailable] * 3 + [MagicMock(text="ok")]
    response, model = generate_content_with_fallback(client, "primary", contents="x")
    assert response.text == "ok"
    assert model == "approved-fallback"
    assert [call.kwargs["model"] for call in client.models.generate_content.call_args_list] == [
        "primary", "primary", "primary", "approved-fallback"
    ]


def test_503_high_demand_exponential_backoff_delays(monkeypatch):
    """HTTP 503 high demand retries with exponential backoff (1s, 2s) and succeeds."""
    import llm

    monkeypatch.delenv("GEMMA_FALLBACK_MODEL", raising=False)
    delays = []
    monkeypatch.setattr(llm.time, "sleep", delays.append)
    client = MagicMock()
    err = Exception("503 UNAVAILABLE: This model is currently experiencing high demand.")
    client.models.generate_content.side_effect = [err, err, MagicMock(text="recovered")]

    res, model = generate_content_with_fallback(client, "gemma-4-26b-a4b-it", contents="x")
    assert res.text == "recovered"
    assert model == "gemma-4-26b-a4b-it"
    assert delays == [1.0, 2.0]


def test_incompatible_cross_provider_fallback_ignored(monkeypatch):
    """Unrelated cross-provider models (e.g. gpt-4) are never used as silent fallback."""
    import llm

    monkeypatch.setenv("GEMMA_FALLBACK_MODEL", "gpt-4o")
    assert llm.get_fallback_model(primary_model="gemma-4-26b-a4b-it") == ""


def test_all_configured_models_fail_reports_tried_models(monkeypatch):
    """When primary and configured fallback both exhaust retries, error names both."""
    import llm

    monkeypatch.setenv("GEMMA_FALLBACK_MODEL", "gemma-2-9b-it")
    monkeypatch.setattr(llm.time, "sleep", lambda _d: None)
    client = MagicMock()
    err = Exception("503 UNAVAILABLE: This model is currently experiencing high demand.")
    client.models.generate_content.side_effect = err

    with pytest.raises(RuntimeError, match="Tried models: gemma-4-26b-a4b-it, gemma-2-9b-it"):
        generate_content_with_fallback(client, "gemma-4-26b-a4b-it", contents="x")


def test_groq_response_adapter_maps_json_and_messages(monkeypatch):
    import llm

    create = MagicMock(return_value=MagicMock(choices=[MagicMock(message=MagicMock(content='{"action":"summarize_results"}'))]))
    groq_client = MagicMock()
    groq_client.chat.completions.create = create
    adapter = llm._GroqModels(groq_client)
    config = MagicMock(system_instruction="system", temperature=0.15, response_mime_type="application/json")
    response = adapter.generate_content(model="llama-3.3-70b-versatile", contents=[MagicMock(role="user", parts=[MagicMock(text="go")])], config=config)
    assert response.text == '{"action":"summarize_results"}'
    assert create.call_args.kwargs["messages"] == [{"role": "user", "content": "system\n\ngo"}]
    assert create.call_args.kwargs["response_format"] == {"type": "json_object"}


def test_groq_adapter_uses_chat_completions_without_google_only_config():
    import llm

    create = MagicMock(return_value=MagicMock(choices=[MagicMock(message=MagicMock(content="ok"))]))
    client = MagicMock()
    client.chat.completions.create = create
    config = MagicMock(system_instruction="instructions", temperature=0.2, response_mime_type=None)
    llm._GroqModels(client).generate_content(
        model="openai/gpt-oss-20b",
        contents=[MagicMock(role="user", parts=[MagicMock(text="task")])],
        config=config,
    )
    request = create.call_args.kwargs
    assert request["model"] == "openai/gpt-oss-20b"
    assert request["messages"] == [{"role": "user", "content": "instructions\n\ntask"}]
    assert "system_instruction" not in request
    assert "response_mime_type" not in request


def test_gpt_oss_request_omits_gemini_temperature_and_keeps_json_mode():
    import llm

    create = MagicMock(return_value=MagicMock(choices=[MagicMock(message=MagicMock(content='{"action":"summarize_results"}'))]))
    client = MagicMock()
    client.chat.completions.create = create
    config = MagicMock(system_instruction="instructions", temperature=0.15, response_mime_type="application/json")
    response = llm._GroqModels(client).generate_content(
        model="openai/gpt-oss-20b",
        contents=[MagicMock(role="user", parts=[MagicMock(text="task")])],
        config=config,
        reasoning_format="parsed",
        reasoning_effort="default",
        metadata={"gemini": True},
    )
    request = create.call_args.kwargs
    assert response.text == '{"action":"summarize_results"}'
    assert "temperature" not in request
    assert request["response_format"] == {"type": "json_object"}
    assert "reasoning_format" not in request
    assert "reasoning_effort" not in request
    assert "metadata" not in request


def test_gpt_oss_request_disables_parallel_tools_and_validates_reasoning_effort():
    import llm

    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="ok"))])
    llm._GroqModels(client).generate_content(
        model="openai/gpt-oss-20b", contents="task",
        tools=[{"type": "function", "function": {"name": "act"}}],
        tool_choice="auto", parallel_tool_calls=True, reasoning_effort="high",
        include_reasoning=True, reasoning_format="hidden",
    )
    request = client.chat.completions.create.call_args.kwargs
    assert request["parallel_tool_calls"] is False
    assert request["reasoning_effort"] == "high"
    assert "reasoning_format" not in request
    assert request["include_reasoning"] is True
    assert request["tool_choice"] == "auto"


def test_groq_tool_choice_is_auto_with_tools_and_omitted_without_tools():
    import llm

    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="ok", tool_calls=[]))])
    adapter = llm._GroqModels(client)
    adapter.generate_content(model="llama-3.3-70b-versatile", contents="task", tools=[{"type": "function", "function": {"name": "act"}}])
    assert client.chat.completions.create.call_args.kwargs["tool_choice"] == "auto"
    adapter.generate_content(model="llama-3.3-70b-versatile", contents="task")
    assert "tool_choice" not in client.chat.completions.create.call_args.kwargs


def test_groq_explicit_tool_restriction_is_preserved():
    import llm

    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="ok", tool_calls=[]))])
    llm._GroqModels(client).generate_content(model="llama-3.3-70b-versatile", contents="task", tools=[{"type": "function", "function": {"name": "allowed"}}], tool_choice={"type": "function", "function": {"name": "allowed"}})
    assert client.chat.completions.create.call_args.kwargs["tool_choice"] == {"type": "function", "function": {"name": "allowed"}}


def test_gpt_oss_tool_call_and_follow_up_messages_are_preserved():
    import llm

    call = MagicMock(id="call_1", model_dump=lambda: {"id": "call_1", "type": "function", "function": {"name": "act", "arguments": "{}"}})
    message = MagicMock(content=None, tool_calls=[call])
    client = MagicMock()
    client.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=message)])
    adapter = llm._GroqModels(client)
    response = adapter.generate_content(model="openai/gpt-oss-20b", contents="task", tools=[{"type": "function", "function": {"name": "act"}}], tool_choice="auto")
    assert response.tool_calls[0] is call
    assert client.chat.completions.create.call_args.kwargs["parallel_tool_calls"] is False
    adapter.generate_content(model="openai/gpt-oss-20b", contents=[{"_groq_message": {"role": "assistant", "content": None, "tool_calls": [call.model_dump()]}}, {"_groq_message": {"role": "tool", "tool_call_id": "call_1", "content": "done"}}])
    assert client.chat.completions.create.call_args.kwargs["messages"][-2:] == [
        {"role": "assistant", "content": None, "tool_calls": [call.model_dump()]},
        {"role": "tool", "tool_call_id": "call_1", "content": "done"},
    ]


def test_http_400_reports_sanitized_provider_parameter_and_message():
    import llm

    error = Exception("Bad Request: gsk_supersecretvalue")
    error.status_code = 400
    error.body = {"error": {"message": "unsupported parameter 'temperature': gsk_supersecretvalue", "param": "temperature"}}
    client = MagicMock()
    client.models.generate_content.side_effect = error
    with pytest.raises(RuntimeError, match="Rejected parameter: 'temperature'.*unsupported parameter") as caught:
        generate_content_with_fallback(client, "openai/gpt-oss-20b", contents="sensitive prompt")
    assert "gsk_supersecretvalue" not in str(caught.value)
    assert "sensitive prompt" not in str(caught.value)


def test_provider_client_initialization_preserves_google_and_groq(monkeypatch):
    import llm

    google_client = MagicMock()
    groq_client = MagicMock()
    monkeypatch.setattr(llm.genai, "Client", MagicMock(return_value=google_client))
    monkeypatch.setattr(llm, "_GroqClient", MagicMock(return_value=groq_client))
    assert llm.get_llm_client("google", "google-test-key") is google_client
    assert llm.get_llm_client("groq", "groq-test-key") is groq_client
    llm.genai.Client.assert_called_once_with(api_key="google-test-key")
    llm._GroqClient.assert_called_once_with("groq-test-key")


def test_http_400_error_is_actionable_without_echoing_provider_body():
    import llm

    error = Exception("unsupported parameter; secret gsk_supersecretvalue")
    error.status_code = 400
    client = MagicMock()
    client.models.generate_content.side_effect = error
    with pytest.raises(RuntimeError, match="HTTP 400.*supported request options") as caught:
        generate_content_with_fallback(client, "openai/gpt-oss-20b", contents="task")
    assert "gsk_supersecretvalue" not in str(caught.value)


@pytest.mark.parametrize("status, message, expected", [(429, "rate limit", "rate limit or quota"), (503, "server error", "temporarily unavailable"), (401, "invalid api key", "authentication failed")])
def test_groq_errors_are_retried_or_reported_safely(monkeypatch, status, message, expected):
    import llm
    monkeypatch.delenv("GEMMA_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda _delay: None)
    client = MagicMock()
    error = Exception(message)
    error.status_code = status
    client.models.generate_content.side_effect = error
    with pytest.raises(RuntimeError, match=expected):
        generate_content_with_fallback(client, "llama-3.3-70b-versatile", contents="x")
    assert client.models.generate_content.call_count == (1 if status == 401 else llm.MAX_TRANSIENT_RETRIES + 1)


def test_provider_configuration_for_groq(monkeypatch):
    import llm
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "mock-groq-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert llm.get_provider() == "groq"
    assert llm.get_provider_api_key("groq") == "mock-groq-key"
    assert llm.get_provider_model("groq") == "llama-3.3-70b-versatile"
