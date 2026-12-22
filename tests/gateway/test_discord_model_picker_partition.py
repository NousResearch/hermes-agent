"""Regression test: Discord /model picker must surface ALL models for a
provider whose list exceeds 25 entries (e.g. Nous curated + Portal free
recommendations), not silently truncate the tail at 25 options.

Discord caps a single Select at 25 options and a View at 5 action rows. The
picker keeps 2 rows for Back/Cancel, so it must partition the model list
across up to 3 select menus. This is what makes free-tier ``:free`` Portal
picks (appended after the curated list) appear on Discord — they previously
fell off the 25-option cliff.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.base import utf16_len
from plugins.platforms.discord.adapter import ModelPickerView


def _all_options(view: ModelPickerView):
    """Flatten every model select menu's options into (label, value).

    Detect selects by their ``model_model_select*`` custom_id (and presence of
    ``.options``) rather than class name — the discord mock in conftest uses a
    ``_FakeSelect`` class, while the real library uses ``discord.ui.Select``.
    """
    out = []
    for child in view.children:
        custom_id = getattr(child, "custom_id", "")
        if isinstance(custom_id, str) and custom_id.startswith("model_model_select"):
            out.extend((opt.label, opt.value) for opt in getattr(child, "options", []))
    return out


def test_nous_free_models_render_across_partitioned_selects():
    # 37 models: 32 curated + 5 free Portal recommendations appended at the tail
    # (the real-world shape that was getting clipped at 25 on Discord).
    models = [
        "anthropic/claude-fable-5",
        "anthropic/claude-opus-4.8",
        "anthropic/claude-sonnet-5",
        "anthropic/claude-haiku-4.5",
        "openai/gpt-5.6-sol",
        "openai/gpt-5.6-sol-pro",
        "openai/gpt-5.6-terra",
        "openai/gpt-5.6-terra-pro",
        "openai/gpt-5.6-luna",
        "openai/gpt-5.6-luna-pro",
        "openai/gpt-5.5",
        "openai/gpt-5.5-pro",
        "openai/gpt-5.4-mini",
        "google/gemini-3-pro-preview",
        "google/gemini-3.1-pro-preview",
        "google/gemini-3.5-flash",
        "x-ai/grok-4.5",
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4-flash",
        "qwen/qwen3.7-max",
        "qwen/qwen3.7-plus",
        "qwen/qwen3.6-35b-a3b",
        "moonshotai/kimi-k2.6",
        "moonshotai/kimi-k2.7-code",
        "minimax/minimax-m3",
        "z-ai/glm-5.2",
        "z-ai/glm-5.1",
        "xiaomi/mimo-v2.5-pro",
        "tencent/hy3",
        "stepfun/step-3.7-flash",
        "nvidia/nemotron-3-super-120b-a12b",
        "sakana/fugu-ultra",
        # --- Portal free recommendations (the tail that was dropped) ---
        "tencent/hy3:free",
        "poolside/laguna-s-2.1:free",
        "inclusionai/ling-3.0-flash:free",
        "stepfun/step-3.7-flash:free",
        "poolside/laguna-xs-2.1:free",
    ]
    assert len(models) == 37

    view = ModelPickerView(
        providers=[
            {
                "slug": "nous",
                "name": "Nous Portal",
                "models": list(models),
                "total_models": len(models),
                "is_current": True,
            }
        ],
        current_model="tencent/hy3",
        current_provider="nous",
        session_key="session-1",
        on_model_selected=lambda *a, **k: None,
        allowed_user_ids={"123"},
    )
    view._selected_provider = "nous"
    view._build_model_select("nous")

    # The tail must render — this is the regression that was failing before
    # multi-select partitioning.
    rendered = [v for _label, v in _all_options(view)]
    assert "tencent/hy3:free" in rendered
    assert "stepfun/step-3.7-flash:free" in rendered
    assert "poolside/laguna-s-2.1:free" in rendered
    assert "inclusionai/ling-3.0-flash:free" in rendered
    assert "poolside/laguna-xs-2.1:free" in rendered

    # Every model must appear exactly once (no truncation, no dupes).
    assert sorted(rendered) == sorted(models)
    assert len(rendered) == 37

    # 37 models => 2 select rows of 25 + 12, plus Back/Cancel = 4 action rows.
    select_rows = [
        c for c in view.children
        if isinstance(getattr(c, "custom_id", ""), str)
        and c.custom_id.startswith("model_model_select")
    ]
    assert len(select_rows) == 2
    assert len(select_rows[0].options) == 25
    assert len(select_rows[1].options) == 12

    # Each option still respects Discord's 100-char utf16 field limit.
    for _label, value in _all_options(view):
        assert utf16_len(value) <= 100

    # No single select exceeds Discord's 25-option hard cap.
    for sel in select_rows:
        assert len(sel.options) <= 25


def test_small_provider_single_select_unchanged():
    """A <25-model provider still renders as a single select menu."""
    models = [f"m/{i}" for i in range(10)]
    view = ModelPickerView(
        providers=[
            {
                "slug": "emoji",
                "name": "Emoji",
                "models": models,
                "total_models": len(models),
                "is_current": False,
            }
        ],
        current_model="m/0",
        current_provider="emoji",
        session_key="session-1",
        on_model_selected=lambda *a, **k: None,
        allowed_user_ids={"123"},
    )
    view._selected_provider = "emoji"
    view._build_model_select("emoji")

    select_rows = [
        c for c in view.children
        if isinstance(getattr(c, "custom_id", ""), str)
        and c.custom_id.startswith("model_model_select")
    ]
    assert len(select_rows) == 1
    assert len(select_rows[0].options) == 10


def test_a_multiplier_row_carries_its_chip_as_the_option_description():
    """Usage-window plans: ``model_labels`` (hermes_cli/model_switch_providers.py) becomes the option's
    second line (``15×`` / ``Free``); every other row and every other account has no description."""
    view = ModelPickerView(
        providers=[{
            "slug": "nous", "name": "Nous Portal", "models": ["example/model-b", "example/model-free:free"],
            "total_models": 2, "is_current": True,
            "model_labels": {"example/model-b": "15×"},
        }],
        current_model="example/model-b", current_provider="nous", session_key="session-1",
        on_model_selected=lambda *a, **k: None, allowed_user_ids={"123"},
    )
    view._selected_provider = "nous"
    view._build_model_select("nous")
    options = {opt.value: opt.description for child in view.children
               if str(getattr(child, "custom_id", "")).startswith("model_model_select")
               for opt in getattr(child, "options", [])}
    assert options == {"example/model-b": "15×", "example/model-free:free": None}


def _paged_view(models, *, total=None):
    view = ModelPickerView(
        providers=[{
            "slug": "experientiallabs", "name": "Experiential Labs", "models": list(models),
            "total_models": total if total is not None else len(models), "is_current": False,
        }],
        current_model="", current_provider="experientiallabs", session_key="session-1",
        on_model_selected=lambda *a, **k: None, allowed_user_ids={"123"},
    )
    view._selected_provider = "experientiallabs"
    return view


def _page_buttons(view):
    return {c.custom_id: c for c in view.children
            if str(getattr(c, "custom_id", "")).startswith("model_page_")}


def test_models_past_the_page_get_prev_next_buttons_and_pages_cover_everything():
    """A 242-model provider (Experiential Labs) must stay reachable: pages of 75, tail never lost."""
    models = [f"model/{i}" for i in range(242)]
    view = _paged_view(models)

    seen = []
    for page in range(4):
        view._build_model_select("experientiallabs", page)
        seen.extend(v for _label, v in _all_options(view))
        buttons = _page_buttons(view)
        assert set(buttons) == {"model_page_prev", "model_page_next"}
        assert buttons["model_page_prev"].disabled is (page == 0)
        assert buttons["model_page_next"].disabled is (page == 3)
        for sel in view.children:
            if str(getattr(sel, "custom_id", "")).startswith("model_model_select"):
                assert len(sel.options) <= 25

    assert seen == models  # every model exactly once, in order

    view._build_model_select("experientiallabs", 99)  # out-of-range page clamps to the last
    assert view._model_page == 3
    assert len(_all_options(view)) == 242 - 3 * 75


def test_a_provider_within_one_page_has_no_page_buttons():
    view = _paged_view([f"model/{i}" for i in range(75)])
    view._build_model_select("experientiallabs")
    assert _page_buttons(view) == {}


@pytest.mark.asyncio
async def test_next_and_prev_page_buttons_actually_move_the_page():
    """The pager buttons must move the view, not merely rebuild it: ``_flip_model_page`` adds
    ``delta`` to ``_model_page``. Calling ``_build_model_select`` directly would still pass if
    the delta were dropped (buttons become no-ops), so this drives the button callbacks."""
    models = [f"model/{i}" for i in range(242)]
    view = _paged_view(models)
    view._build_model_select("experientiallabs")

    edits = []

    async def edit_message(**kwargs):
        edits.append(kwargs["embed"])

    interaction = SimpleNamespace(
        user=SimpleNamespace(id=123),
        channel_id=456,
        data={"values": []},
        response=SimpleNamespace(
            defer=AsyncMock(), send_message=AsyncMock(),
            edit_message=AsyncMock(side_effect=edit_message),
        ),
        edit_original_response=AsyncMock(),
    )

    await view._on_next_page(interaction)
    assert view._model_page == 1
    assert _all_options(view)[0][1] == "model/75"
    assert "76–150 of 242" in edits[-1].description
    assert "page 2/4" in edits[-1].description

    await view._on_prev_page(interaction)
    assert view._model_page == 0
    assert _all_options(view)[0][1] == "model/0"
    assert "1–75 of 242" in edits[-1].description
