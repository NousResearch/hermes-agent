"""The prompt of an image or vision call stays out of INFO log lines, which reach ``hermes debug share`` uploads."""

import asyncio
import json
import logging

import pytest

PROMPT = "private product concept\nprivate continuation"


def _assert_only_the_length_is_logged(caplog):
    info = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any(f"{len(PROMPT)} characters" in line for line in info), info
    assert not any("private" in line for line in info), info
    assert any("private" in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)


@pytest.mark.parametrize("sources", [[], ["https://example.com/image.png"]])
def test_image_request_keeps_its_prompt_out_of_info_lines(monkeypatch, caplog, sources):
    from tools import image_generation_tool as image

    monkeypatch.setattr(image, "fal_key_is_configured", lambda: True)
    monkeypatch.setattr(image, "_inline_fal_sources", lambda urls: urls)
    model_id = "fal-ai/flux-2/klein/9b"
    with caplog.at_level(logging.DEBUG, logger=image.__name__):
        _, arguments = image._prepare_fal_request(model_id, image.FAL_MODELS[model_id], PROMPT, "square", None, None, sources)
    assert arguments["prompt"] == PROMPT
    _assert_only_the_length_is_logged(caplog)


@pytest.mark.parametrize("kind", ["image", "video"])
def test_analysis_keeps_its_prompt_out_of_info_lines(caplog, kind):
    from tools import vision_tools as vision

    seen = []

    async def stage(prompt, debug_call_data, temp_paths):
        seen.append(prompt)
        return "useful analysis", None

    with caplog.at_level(logging.DEBUG, logger=vision.__name__):
        result = asyncio.run(vision._run_analysis(kind, "https://example.com/media", PROMPT, "test-model", stage))
    assert seen == [PROMPT] and json.loads(result)["analysis"] == "useful analysis"
    _assert_only_the_length_is_logged(caplog)
