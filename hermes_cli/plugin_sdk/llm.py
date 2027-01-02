"""`Services.llm`: text, image and structured calls through the plugin's host LLM facade."""

import asyncio
import base64
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.plugin_llm import PluginLlmCompleteResult, PluginLlmStructuredResult
    from hermes_sdk.projection import Json
    from hermes_sdk.services import Completion, Image
    from .activation import Registrar


def _picture(image: "Image") -> tuple[str, bytes]:
    mime, data = image
    if not isinstance(mime, str) or not isinstance(data, bytes):
        raise TypeError("An image is a (mime type, bytes) pair")
    return mime, data


def _with_images(messages: Sequence[Mapping[str, object]], images: Sequence["Image"]) -> list[dict[str, object]]:
    sent = [dict(m) for m in messages]
    parts: list[object] = []
    for image in images:
        mime, data = _picture(image)
        url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        parts.append({"type": "image_url", "image_url": {"url": url}})
    if not parts:
        return sent
    for message in reversed(sent):
        if message.get("role") == "user":
            content = message.get("content")
            text = [{"type": "text", "text": content}] if isinstance(content, str) else content
            message["content"] = [*(text if isinstance(text, list) else ()), *parts]
            return sent
    sent.append({"role": "user", "content": parts})
    return sent


def _blocks(inputs: Sequence["str | Image"]) -> list[dict[str, object]]:
    blocks: list[dict[str, object]] = []
    for item in inputs:
        if isinstance(item, str):
            blocks.append({"type": "text", "text": item})
        else:
            mime, data = _picture(item)
            blocks.append({"type": "image", "data": data, "mime_type": mime})
    return blocks


def _structured_call(
    instructions: str,
    inputs: Sequence["str | Image"],
    schema: Mapping[str, object] | None,
    system: str | None,
    **options: object,
) -> dict[str, object]:
    return {
        "instructions": instructions,
        "input": _blocks(inputs),
        "json_schema": None if schema is None else dict(schema),
        "json_mode": schema is None,
        "system_prompt": system,
        **options,
    }


class _Llm:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence["Image"] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        self._check()
        return self._ctx.llm.complete(
            _with_images(messages, images),
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        ).text

    async def acomplete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence["Image"] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        self._check()
        result = await self._ctx.llm.acomplete(
            _with_images(messages, images),
            max_tokens=max_tokens,
            task=task,
            purpose=purpose,
            temperature=temperature,
            timeout=timeout,
        )
        return result.text

    def answer(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence["Image"] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> "Completion":
        self._check()
        result = self._ctx.llm.complete(
            _with_images(messages, images),
            max_tokens=max_tokens, task=task, purpose=purpose, temperature=temperature, timeout=timeout,
            provider=provider, model=model, report_route=True,
        )
        return self._completion(result)

    async def aanswer(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence["Image"] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> "Completion":
        self._check()
        result = await self._ctx.llm.acomplete(
            _with_images(messages, images),
            max_tokens=max_tokens, task=task, purpose=purpose, temperature=temperature, timeout=timeout,
            provider=provider, model=model, report_route=True,
        )
        return await asyncio.to_thread(self._completion, result)

    def structured(
        self,
        instructions: str,
        inputs: Sequence["str | Image"],
        *,
        schema: Mapping[str, object] | None = None,
        system: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> "Completion":
        self._check()
        result = self._ctx.llm.complete_structured(**_structured_call(
            instructions, inputs, schema, system,
            max_tokens=max_tokens, task=task, purpose=purpose, temperature=temperature, timeout=timeout,
        ))
        return self._completion(result, result.parsed)

    async def astructured(
        self,
        instructions: str,
        inputs: Sequence["str | Image"],
        *,
        schema: Mapping[str, object] | None = None,
        system: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> "Completion":
        self._check()
        result = await self._ctx.llm.acomplete_structured(**_structured_call(
            instructions, inputs, schema, system,
            max_tokens=max_tokens, task=task, purpose=purpose, temperature=temperature, timeout=timeout,
        ))
        return await asyncio.to_thread(self._completion, result, result.parsed)

    def _completion(self, result: "PluginLlmCompleteResult | PluginLlmStructuredResult",
                    data: "Json" = None) -> "Completion":
        from hermes_sdk.services import Completion

        usage = result.usage
        cached, written = usage.cache_read_tokens, usage.cache_write_tokens
        buckets = {
            "input_tokens": max(0, usage.input_tokens - cached - written),
            "output_tokens": usage.output_tokens,
            "cache_read_tokens": cached,
            "cache_write_tokens": written,
        }
        return Completion(
            result.text, result.model, data, result.provider, usage.input_tokens, usage.output_tokens,
            self._ctx.models.usage_cost(result.provider, result.model, buckets),
        )
