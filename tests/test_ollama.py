"""The request is built for real; only the HTTP transport is fake."""

import base64
import io
import json
from urllib.parse import urlsplit

import httpx
import pytest
from conftest import make_document
from PIL import Image

from docflow.config import Settings
from docflow.errors import ConfigError, PermanentError, ServiceDownError, TransientError
from docflow.extractors import build_extractor
from docflow.extractors.ollama import MAX_IMAGE_SIDE, OllamaExtractor
from docflow.reader import Cell, LoadedFile, Page

FILE = LoadedFile([Page(Image.new("RGB", (3000, 100)), [[Cell(0, 0, 1, 1, "Рахунок № 1")]], "ocr")])
GOOD = make_document().model_dump_json()


def reply(text, done_reason="stop"):
    return httpx.Response(200, json={"message": {"role": "assistant", "content": text}, "done_reason": done_reason})


def run(settings, *responses):
    queue, requests = list(responses), []

    def handler(request):
        requests.append(request)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        return OllamaExtractor(settings, client).extract(FILE), requests
    finally:
        assert not queue


def test_request_and_result(settings):
    result, (request,) = run(settings, reply(GOOD))
    assert result.document == make_document()
    assert result.cost_usd == 0
    body = json.loads(request.content)
    assert body["model"] == settings.ollama_model
    assert body["format"]["properties"].keys() == make_document().model_dump().keys()
    assert body["options"]["temperature"] == 0 and body["stream"] is False
    user = body["messages"][1]
    assert "Рахунок № 1" not in user["content"]  # OCR errors would leak into the answer
    image = Image.open(io.BytesIO(base64.b64decode(user["images"][0])))
    assert max(image.size) == MAX_IMAGE_SIDE


def test_documents_stay_on_this_machine_by_default(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.test:3128")
    extractor = OllamaExtractor(Settings(_env_file=None))
    assert urlsplit(extractor.url).hostname == "127.0.0.1"
    assert extractor._client.trust_env is False


@pytest.mark.parametrize("model", ["gemma4:cloud", "gemma4:31b-cloud"])
def test_cloud_models_are_refused(settings, model):
    with pytest.raises(ConfigError, match="хмарна"):
        OllamaExtractor(settings.model_copy(update={"ollama_model": model}))


@pytest.mark.parametrize(
    "bad", [reply(GOOD[:50], "length"), reply("{}"), reply("not json"), httpx.Response(200, json={})]
)
def test_bad_output_is_retried_once_with_other_sampling(settings, bad):
    result, requests = run(settings, bad, reply(GOOD))
    assert result.document == make_document()
    first, second = (json.loads(r.content)["options"] for r in requests)
    assert first != second


def test_bad_output_twice_is_transient(settings):
    with pytest.raises(TransientError):
        run(settings, reply("{}"), reply("{}"))


@pytest.mark.parametrize(
    ("answer", "error", "hint"),
    [
        (httpx.ConnectError("refused"), ConfigError, "ollama serve"),
        (httpx.Response(404, json={"error": "model not found"}), ConfigError, "ollama pull qwen3.5"),
        (httpx.ReadTimeout("slow"), TransientError, "ReadTimeout"),
        (httpx.Response(500, json={"error": "out of memory"}), TransientError, "out of memory"),
        (httpx.Response(400, json={"error": "prompt too long"}), PermanentError, "too long"),
        (httpx.Response(200, text="<html>"), TransientError, "JSON"),
    ],
)
def test_failures(settings, answer, error, hint):
    with pytest.raises(error, match=hint):
        run(settings, answer)


def test_wrong_address_is_a_config_error(settings):
    extractor = OllamaExtractor(settings.model_copy(update={"ollama_url": "127.0.0.1:11434"}))
    with pytest.raises(ConfigError, match="OLLAMA_URL"):
        extractor.extract(FILE)


def test_mode_is_selected_by_settings(settings):
    extractor = build_extractor(settings.model_copy(update={"extractor": "ollama"}))
    assert extractor.name == f"ollama:{settings.ollama_model}"
    assert extractor.reads_images is True


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ConnectTimeout("no route")])
def test_server_that_is_down_is_told_apart_from_a_wrong_setup(settings, error):
    with pytest.raises(ServiceDownError, match="ollama serve"):
        run(settings, error)
    with pytest.raises(ConfigError) as info:
        run(settings, httpx.Response(404, json={"error": "model not found"}))
    assert not isinstance(info.value, ServiceDownError)


@pytest.mark.parametrize("body", [[1], "text", 5, None])
def test_json_of_unexpected_shape_is_transient(settings, body):
    with pytest.raises(TransientError, match="неочікуваної форми"):
        run(settings, httpx.Response(200, content=json.dumps(body)))


@pytest.mark.parametrize("message", [None, [1], "text", {"content": None}, {"content": 5}])
def test_reply_without_usable_message_is_transient(settings, message):
    bad = {"done_reason": "stop", "message": message}
    with pytest.raises(TransientError, match="двічі не дала"):
        run(settings, httpx.Response(200, json=bad), httpx.Response(200, json=bad))


def test_messages_for_people_are_in_ukrainian(settings):
    for answer, text in [
        (httpx.ReadTimeout("slow"), "Збій зв'язку з Ollama"),
        (httpx.Response(500, text="x"), "Ollama відповіла помилкою 500"),
        (httpx.Response(400, text="x"), "Ollama відповіла помилкою 400"),
        (httpx.Response(200, text="<html>"), "Ollama повернула не JSON"),
    ]:
        with pytest.raises((TransientError, PermanentError), match=text):
            run(settings, answer)
