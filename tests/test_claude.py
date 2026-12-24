"""The request goes through the real SDK; only the HTTP transport is fake."""

import json

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage, BetaMessageIterationUsage, BetaUsage
from conftest import make_document
from PIL import Image

from docflow.errors import ConfigError, PermanentError, ServiceDownError, TransientError
from docflow.extractors.claude import ClaudeExtractor
from docflow.reader import Cell, LoadedFile, Page

FILE = LoadedFile([Page(Image.new("RGB", (3000, 100)), [[Cell(0, 0, 1, 1, "Рахунок № 1")]], "ocr")])


def reply(text, stop_reason="end_turn", model="claude-opus-5-6", **usage):
    return httpx2.Response(200, json={
        "id": "msg_1", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}] if text is not None else [],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 500, **usage},
    })  # fmt: skip


def failure(status, message="x"):
    return httpx2.Response(status, json={"type": "error", "error": {"type": "e", "message": message}})


def run(settings, *responses):
    queue, requests = list(responses), []

    def handler(request):
        requests.append(request)
        return queue.pop(0)

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)
    try:
        return ClaudeExtractor(settings, client).extract(FILE), requests
    finally:
        assert not queue


GOOD = make_document().model_dump_json()


def test_request_and_result(settings):
    result, (request,) = run(settings, reply(GOOD))
    assert result.document == make_document()
    assert result.cost_usd == pytest.approx(0.014)
    body = json.loads(request.content)
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    image, text = body["messages"][0]["content"]
    assert image["type"] == "image" and "Рахунок № 1" in text["text"]


@pytest.mark.parametrize("bad", [reply(GOOD[:50], "max_tokens"), reply("{}", "schema_enforcement_failed")])
def test_invalid_output_gets_a_second_chance(settings, bad):
    result, requests = run(settings, bad, reply(GOOD))
    assert result.document.number == "СФ-0001" and len(requests) == 2


def test_error_mapping(settings):
    for response, error in [
        (failure(401), ConfigError),
        (failure(404), ConfigError),
        (failure(400, "Your credit balance is too low"), ConfigError),
        (failure(400), PermanentError),
        (failure(429), ServiceDownError),
        (failure(500), ServiceDownError),
        (failure(529), ServiceDownError),
        (reply(None, "max_tokens"), TransientError),
        (reply(None, "refusal"), PermanentError),
    ]:
        with pytest.raises(error):
            run(settings, *[response] * (2 if error is TransientError else 1))


@pytest.mark.parametrize(("status", "maybe"), [(500, True), (529, True), (429, False), (408, False)])
def test_only_a_server_error_may_be_the_fault_of_a_document(settings, status, maybe):
    with pytest.raises(ServiceDownError) as info:
        run(settings, failure(status))
    assert info.value.maybe_document is maybe


def test_missing_key_is_a_config_error(settings, monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))
    with pytest.raises(ConfigError, match="Немає ключа Claude API"):
        ClaudeExtractor(settings).extract(FILE)


def test_messages_for_people_are_in_ukrainian(settings):
    for responses, text in [
        ([failure(401)], "не прийняв ключ або модель"),
        ([failure(400, "Your credit balance is too low")], "Недостатньо коштів"),
        ([failure(400)], "відхилив запит"),
        ([failure(413)], "завеликий"),
        ([failure(429)], "помилка 429"),
        ([failure(422)], "помилкою 422"),
        ([reply(None, "refusal")], "відмовилася"),
        ([reply("{}"), reply("{}")], "двічі не дала"),
    ]:
        with pytest.raises((ConfigError, PermanentError, TransientError), match=text):
            run(settings, *responses)


@pytest.mark.parametrize(
    ("failure", "error", "text"),
    [
        (httpx2.ConnectError, ServiceDownError, "Claude API недоступний"),
        (httpx2.ConnectTimeout, ServiceDownError, "Claude API недоступний"),
        # Connected but too slow: it may be this document, and it must not block the others forever.
        (httpx2.ReadTimeout, TransientError, "не відповів вчасно"),
    ],
)
def test_no_connection_is_not_the_fault_of_a_document(settings, failure, error, text):
    def broken(request):
        raise failure("x", request=request)

    http = httpx2.Client(transport=httpx2.MockTransport(broken))
    client = anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)
    with pytest.raises(error, match=text) as info:
        ClaudeExtractor(settings, client).extract(FILE)
    assert not getattr(info.value, "maybe_document", False)


def test_failures_report_what_they_cost(settings):
    """1000 input and 500 output tokens per reply: $0.014."""
    for responses, cost in [
        ([reply(None, "refusal")], 0.014),
        ([reply(GOOD[:50], "max_tokens"), reply(None, "max_tokens")], None),  # usage of an invalid reply is lost
        ([reply(None, "max_tokens"), reply(None, "max_tokens")], 0.028),
    ]:
        with pytest.raises((PermanentError, TransientError)) as e:
            run(settings, *responses)
        assert e.value.cost_usd == (cost and pytest.approx(cost))


OPUS, SONNET, UNKNOWN = "claude-opus-5-6", "claude-sonnet-5-6", "claude-unknown"
NO_MODEL = object()  # the key is absent


def step(kind, model, tokens_in=1000, tokens_out=500, cache=0):
    entry = {"type": kind, "input_tokens": tokens_in, "output_tokens": tokens_out,
             "cache_read_input_tokens": cache, "cache_creation_input_tokens": cache}  # fmt: skip
    return entry if model is NO_MODEL else {**entry, "model": model}


@pytest.mark.parametrize(
    ("answered_by", "iterations", "cost"),
    [
        # One attempt, 1000 tokens in and 500 out, however it is described.
        (OPUS, None, 0.014),
        (OPUS, [], 0.014),
        (OPUS, [step("message", None)], 0.014),
        (OPUS, [step("message", NO_MODEL)], 0.014),
        (OPUS, [step("message", OPUS)], 0.014),
        (OPUS, [step("message", None, cache=None)], 0.014),
        (f"{OPUS}-20261101", [step("message", f"{OPUS}-20261101")], 0.014),
        (SONNET, [step("fallback_message", SONNET)], 0.007),  # sticky routing: the first model did not run
        (UNKNOWN, [step("message", None)], None),
        # Several attempts of one model.
        (OPUS, [step("message", None), step("message", None)], 0.028),
        # A fallback: both models are billed, each at its own price.
        (SONNET, [step("message", OPUS, 6000, 1500), step("fallback_message", SONNET, cache=None)], 0.054 + 0.007),
        (SONNET, [step("message", f"{OPUS}-20261101", 6000, 1500), step("fallback_message", None)], 0.054 + 0.007),
        (SONNET, [step("message", OPUS, cache=1000), step("fallback_message", SONNET)], 0.0192 + 0.007),
        # Nobody knows who declined, or what it charges: not the price of the cheaper model that answered.
        (SONNET, [step("message", None), step("fallback_message", SONNET)], None),
        (SONNET, [step("message", NO_MODEL), step("fallback_message", SONNET)], None),
        (SONNET, [step("message", UNKNOWN), step("fallback_message", SONNET)], None),
    ],
)
def test_cost_of_every_shape_of_usage(settings, answered_by, iterations, cost):
    """The JSON goes through the real SDK, so these are the objects it builds."""
    result, _ = run(settings, reply(GOOD, model=answered_by, iterations=iterations))
    assert result.cost_usd == (cost and pytest.approx(cost))


def test_sdk_types_have_the_shapes_tested_above(settings):
    entry = step("message", None)
    usage = BetaUsage.model_validate({"input_tokens": 1000, "output_tokens": 500, "iterations": [entry]})
    assert isinstance(usage.iterations[0], BetaMessageIterationUsage) and usage.iterations[0].model is None
    message = BetaMessage.model_validate({**reply(GOOD).json(), "usage": usage.model_dump()})
    assert ClaudeExtractor(settings, client=object())._cost(message) == pytest.approx(0.014)


def test_worst_case_is_above_a_real_bill_and_grows_with_pages(settings):
    extractor = ClaudeExtractor(settings, client=object())
    page = Page(Image.new("RGB", (1654, 2339)), [[Cell(0, 0, 1, 1, "Рахунок № 1" * 100)]], "ocr")
    one, five = (extractor.worst_case_usd(LoadedFile([page] * n)) for n in (1, 5))
    assert 0.64 < one < 0.75 < five < 1  # two replies of 16 000 tokens are $0.64
