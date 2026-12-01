"""Políticas transversais aplicadas a todas as ferramentas do MCP Brasil.

1. `GuardMiddleware` (tools/call):
   - orçamento de tempo abaixo do timeout do cliente Hermes (120 s);
   - falhas de fonte externa viram aviso textual padronizado, com órgão e
     link oficial; só parâmetro inválido vira erro (`isError`). O cliente
     Hermes abre um circuit breaker por servidor após 3 erros seguidos
     (tools/mcp/client.py), e as ~549 ferramentas estão num único servidor;
   - corte de respostas grandes em fronteira de linha, preservando a fonte;
   - log de duração e falhas.
2. `PolishTransform` (tools/list):
   - converte a seção `Args:` das docstrings em `description` de cada
     parâmetro no inputSchema (o FastMCP 3.2.3 não faz isso) e remove
     `Args:`/`Returns:` da descrição, que o tool_search corta em 500 chars;
   - anota `readOnlyHint`/`idempotentHint`/`openWorldHint`.
3. `route_batch_through_server`: `executar_lote` passa a chamar as
   ferramentas pelo servidor (com overrides e middleware), não as funções
   upstream originais capturadas no startup.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Sequence

import anyio
from fastmcp.exceptions import NotFoundError, ToolError
from fastmcp.server.middleware import Middleware
from fastmcp.server.transforms import Transform
from fastmcp.tools.base import ToolResult
from mcp.types import TextContent, ToolAnnotations
from pydantic import ValidationError as PydanticValidationError

from _background import BasePreparando
from _compat import ParametroInvalido
from _format import fonte_do_tool

log = logging.getLogger("mcp_brasil.hermes")

TOOL_TIMEOUT = float(os.environ.get("MCP_BRASIL_TOOL_TIMEOUT", "100") or 100)
MAX_RESPONSE_CHARS = int(os.environ.get("MCP_BRASIL_MAX_RESPONSE_CHARS", "14000") or 14000)

# Ferramentas que alteram estado local (cache/base em disco). Não são
# destrutivas, mas não são "somente leitura".
_STATEFUL = re.compile(r"(^|_)refrescar_")


def _text(message: str, meta: dict | None = None) -> ToolResult:
    # Ferramentas `-> str` têm output schema {"result": str} com wrap_result;
    # sem structured_content o cliente FastMCP/MCP rejeita a resposta.
    merged = {"fastmcp": {"wrap_result": True}}
    if meta:
        merged.update(meta)
    return ToolResult(
        content=[TextContent(type="text", text=message)],
        structured_content={"result": message},
        meta=merged,
    )


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    while exc is not None and exc not in seen:
        seen.append(exc)
        exc = exc.__cause__ or exc.__context__
    return seen


def _short_reason(exc: BaseException) -> str:
    name = type(exc).__name__
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    if isinstance(exc, TimeoutError) or "timed out" in text.lower() or "timeout" in name.lower():
        return "tempo de resposta esgotado"
    status = re.search(r"\b(4\d\d|5\d\d)\b", text)
    if status:
        return f"HTTP {status.group(1)}"
    if "Name or service not known" in text or "getaddrinfo" in text or "DNS" in text:
        return "falha de DNS"
    if "JSON" in text or "Expecting value" in text:
        return "resposta em formato inesperado"
    return "falha de conexão ou de leitura da resposta" if not text else f"{name}"


def _fonte_indisponivel(tool: str, motivo: str) -> str:
    orgao, url = fonte_do_tool(tool)
    link = f" Fonte oficial: {url}" if url else ""
    return (
        f"Fonte indisponível: {orgao} ({motivo}). "
        f"A consulta não foi concluída; isso não indica ausência de dados.{link}"
    )


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    lines = text.rstrip().splitlines()
    source = next((line for line in reversed(lines[-3:]) if line.startswith("Fonte")), None)
    note = (
        f"[Resposta reduzida: {limit} de {len(text)} caracteres. "
        "Refine os filtros (período, UF, município) ou use a paginação.]"
    )
    budget = limit - len(note) - (len(source) + 2 if source else 0) - 4
    kept, size = [], 0
    for line in lines:
        if size + len(line) + 1 > budget:
            break
        kept.append(line)
        size += len(line) + 1
    parts = ["\n".join(kept), note] + ([source] if source and source not in kept else [])
    return "\n\n".join(parts)


class GuardMiddleware(Middleware):
    async def on_call_tool(self, context, call_next):
        name = context.message.name
        started = time.monotonic()
        try:
            with anyio.fail_after(TOOL_TIMEOUT):
                result = await call_next(context)
        except NotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001 - classificação em _handle_error
            return await self._handle_error(context, name, exc, time.monotonic() - started)
        elapsed = time.monotonic() - started
        log.info("tool=%s ok em %.1fs", name, elapsed)
        return self._limit(result)

    async def _handle_error(self, context, name: str, exc: BaseException, elapsed: float) -> ToolResult:
        chain = _chain(exc)
        root = chain[-1]
        if any(isinstance(item, BasePreparando) for item in chain):
            base = next(item for item in chain if isinstance(item, BasePreparando)).nome
            log.info("tool=%s aguardando preparo da base %s", name, base)
            orgao, url = fonte_do_tool(name)
            link = f" Fonte: {url}" if url else ""
            return _text(
                f"A base oficial {base} está sendo baixada em segundo plano. "
                f"Tente a mesma consulta novamente em 1 a 3 minutos.{link}"
            )
        param = next((item for item in chain if isinstance(item, ParametroInvalido)), None)
        if param is not None:
            log.info("tool=%s parâmetro inválido: %s", name, param)
            raise ToolError(f"Parâmetro inválido: {param}") from None
        if await self._is_argument_validation(context, name, chain):
            log.info("tool=%s argumentos rejeitados pelo schema", name)
            raise exc
        if isinstance(exc, ToolError) and exc.__cause__ is None and exc.__context__ is None:
            # ToolError explícito da própria ferramenta: mensagem já é para o modelo.
            raise exc
        if isinstance(exc, TimeoutError) and elapsed >= TOOL_TIMEOUT - 1:
            motivo = f"sem resposta em {TOOL_TIMEOUT:.0f} s; tente filtros mais específicos"
        else:
            motivo = _short_reason(root)
        log.warning("tool=%s falha de fonte em %.1fs: %s: %s", name, elapsed, type(root).__name__, root)
        return _text(_fonte_indisponivel(name, motivo))

    @staticmethod
    async def _is_argument_validation(context, name: str, chain: list[BaseException]) -> bool:
        errors = [item for item in chain if isinstance(item, PydanticValidationError)]
        if not errors:
            return False
        try:
            tool = await context.fastmcp_context.fastmcp.get_tool(name)
            params = set((tool.parameters or {}).get("properties", {}))
        except Exception:  # noqa: BLE001
            return False
        for error in errors:
            locations = [entry.get("loc") or () for entry in error.errors()]
            if locations and all(loc and str(loc[0]) in params for loc in locations):
                return True
        return False

    @staticmethod
    def _limit(result: ToolResult) -> ToolResult:
        blocks = getattr(result, "content", None) or []
        texts = [block.text for block in blocks if isinstance(block, TextContent)]
        total = sum(len(text) for text in texts)
        if total <= MAX_RESPONSE_CHARS or len(texts) != len(blocks):
            return result
        text = _truncate("\n\n".join(texts), MAX_RESPONSE_CHARS)
        structured = getattr(result, "structured_content", None)
        if structured is None or (isinstance(structured, dict) and set(structured) == {"result"}):
            return _text(text, getattr(result, "meta", None))
        # Saída estruturada própria da ferramenta: preserva o objeto e reduz só o texto.
        return ToolResult(content=[TextContent(type="text", text=text)],
                          structured_content=structured, meta=getattr(result, "meta", None))


_ARGS_HEADER = re.compile(r"^(\s*)(Args|Arguments|Parâmetros|Parametros):\s*$")
_SECTION_HEADER = re.compile(r"^(\s*)[A-ZÀ-Ú][\wÀ-ú ]*:\s*$")
_ARG_LINE = re.compile(r"^(\s+)(\*{0,2}\w+)(?:\s*\([^)]*\))?\s*:\s*(.*)$")


def split_docstring(description: str) -> tuple[str, dict[str, str]]:
    """Separa a descrição livre das seções Args/Returns de uma docstring Google."""
    if not description:
        return description, {}
    lines = description.splitlines()
    kept: list[str] = []
    args: dict[str, str] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        header = _ARGS_HEADER.match(line)
        returns = re.match(r"^(\s*)(?:Returns|Retorna|Retorno|Raises|Yields):\s*$", line)
        if not header and not returns:
            kept.append(line)
            index += 1
            continue
        base_indent = len((header or returns).group(1))
        index += 1
        current: str | None = None
        item_indent: int | None = None
        while index < len(lines):
            entry = lines[index]
            stripped = entry.strip()
            indent = len(entry) - len(entry.lstrip())
            if stripped and indent <= base_indent:
                break  # fim da seção
            if header and stripped:
                match = _ARG_LINE.match(entry)
                if match and (item_indent is None or len(match.group(1)) == item_indent):
                    item_indent = len(match.group(1))
                    current = match.group(2).lstrip("*")
                    args[current] = match.group(3).strip()
                elif current is not None:
                    args[current] = (args[current] + " " + stripped).strip()
            index += 1
    text = "\n".join(kept).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, args


class PolishTransform(Transform):
    """Ajusta descrições, schemas e anotações expostos em tools/list."""

    async def list_tools(self, tools: Sequence) -> Sequence:
        return [self._polish(tool) for tool in tools]

    def _polish(self, tool):
        description, args = split_docstring(tool.description or "")
        parameters = dict(tool.parameters or {})
        properties = {name: dict(schema) for name, schema in (parameters.get("properties") or {}).items()}
        for name, text in args.items():
            if name in properties and text and not properties[name].get("description"):
                properties[name]["description"] = text
        if properties:
            parameters["properties"] = properties
        stateful = bool(_STATEFUL.search(tool.name))
        current = tool.annotations.model_dump(exclude_none=True) if tool.annotations else {}
        annotations = ToolAnnotations(**{
            "readOnlyHint": not stateful,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
            **current,
        })
        polished = tool.model_copy(update={
            "description": description or tool.description,
            "parameters": parameters,
            "annotations": annotations,
        })
        return polished


def route_batch_through_server(mcp) -> None:
    """Faz `executar_lote` usar as ferramentas registradas (com overrides)."""
    from mcp_brasil._shared import batch

    class _Router(dict):
        def get(self, name, default=None):  # noqa: D401 - interface de dict
            if not name:
                return default

            async def call(**arguments):
                result = await mcp.call_tool(name, arguments)
                return "\n\n".join(
                    block.text for block in (result.content or []) if isinstance(block, TextContent)
                ) or "(sem conteúdo textual)"

            return call

    batch._dispatch = _Router(batch._dispatch)


def install(mcp) -> None:
    mcp.add_middleware(GuardMiddleware())
    mcp.add_transform(PolishTransform())
    route_batch_through_server(mcp)
