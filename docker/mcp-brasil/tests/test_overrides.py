"""Testes dos overrides Hermes do MCP Brasil (sem rede).

Rodam no ambiente do container upstream, que tem `mcp_brasil` e `fastmcp`:

    docker run --rm -v ./docker/mcp-brasil:/app/hermes:ro --entrypoint sh \
      mcp-brasil:2efb2583 -c "uv pip install -q pytest && \
      /app/.venv/bin/python -m pytest -q -p no:cacheprovider /app/hermes/tests"
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp_brasil")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MCP_BRASIL_TOOL_SEARCH", "none")

import httpx  # noqa: E402
from fastmcp import Client, FastMCP  # noqa: E402

import _background  # noqa: E402
import _format  # noqa: E402
import _guard  # noqa: E402
import pix  # noqa: E402
from _compat import OVERRIDDEN, ParametroInvalido  # noqa: E402


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("hermes_bootstrap", HERE / "bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def server():
    bootstrap = _load_bootstrap()
    bootstrap.install_all()
    return bootstrap.mcp


def _text(result) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "text", None))


# --- catálogo -------------------------------------------------------------

def test_overrides_registrados_e_catalogo_polido(server):
    async def run():
        async with Client(server) as client:
            return await client.list_tools()

    tools = {tool.name: tool for tool in asyncio.run(run())}
    assert OVERRIDDEN, "nenhum override registrado"
    missing = sorted(name for name in OVERRIDDEN if name not in tools)
    assert not missing, f"overrides sem ferramenta publicada: {missing}"
    for name, tool in tools.items():
        assert "Args:" not in (tool.description or ""), name
        assert tool.annotations is not None and tool.annotations.openWorldHint is True, name
    for name in OVERRIDDEN:
        assert "telegram" not in (tools[name].description or "").lower(), name
    assert tools["anp_precos_refrescar_anp_precos"].annotations.readOnlyHint is False if "anp_precos_refrescar_anp_precos" in tools else True
    assert tools["pix_estatisticas_nacionais"].annotations.readOnlyHint is True



def test_nomes_cabem_no_limite_do_hermes(server):
    import _nomes

    async def run():
        async with Client(server) as client:
            return await client.list_tools()

    tools = {tool.name for tool in asyncio.run(run())}
    longos = sorted(n for n in tools if len(_nomes.PREFIXO_HERMES + n) > _nomes.LIMITE_HERMES)
    assert not longos, f"nomes acima de 64 caracteres no Hermes: {longos}"
    assert "compras_contratosgovbr_empenhos_contrato" in tools
    assert "compras_contratosgovbr_consultar_empenhos_contrato" not in tools

def test_executar_lote_usa_ferramentas_com_override(server):
    async def run():
        async with Client(server) as client:
            return await client.call_tool("executar_lote", {"consultas": [
                {"tool": "pix_estatisticas_nacionais", "args": {"ano": 2019, "mes": 1}},
            ]})

    text = _text(asyncio.run(run()))
    assert "ano deve estar entre 2020" in text


# --- middleware -----------------------------------------------------------

def _guarded(**tools) -> FastMCP:
    app = FastMCP("teste")
    for name, fn in tools.items():
        app.tool(name=name)(fn)
    app.add_middleware(_guard.GuardMiddleware())
    return app


def _call(app, name, args=None):
    async def run():
        async with Client(app) as client:
            return await client.call_tool(name, args or {}, raise_on_error=False)
    return asyncio.run(run())


def test_falha_de_fonte_vira_aviso_sem_isError():
    async def saude_falha() -> str:
        raise httpx.ConnectError("[Errno -2] Name or service not known")

    result = _call(_guarded(saude_falha=saude_falha), "saude_falha")
    assert not result.is_error
    text = _text(result)
    assert text.startswith("Fonte indisponível: CNES/Ministério da Saúde")
    assert "https://apidadosabertos.saude.gov.br/" in text
    assert "não indica ausência de dados" in text


def test_parametro_invalido_vira_isError():
    async def pix_teste() -> str:
        raise ParametroInvalido("mes deve estar entre 1 e 12")

    result = _call(_guarded(pix_teste=pix_teste), "pix_teste")
    assert result.is_error
    assert "Parâmetro inválido: mes deve estar entre 1 e 12" in _text(result)


def test_argumento_fora_do_schema_vira_isError():
    async def tse_teste(ano: int) -> str:
        return str(ano)

    result = _call(_guarded(tse_teste=tse_teste), "tse_teste", {"ano": "abc"})
    assert result.is_error


def test_orcamento_de_tempo(monkeypatch):
    monkeypatch.setattr(_guard, "TOOL_TIMEOUT", 0.2)

    async def ibge_lento() -> str:
        await asyncio.sleep(5)
        return "nunca"

    started = time.monotonic()
    result = _call(_guarded(ibge_lento=ibge_lento), "ibge_lento")
    assert time.monotonic() - started < 3
    assert not result.is_error
    assert "sem resposta em 0 s" in _text(result) or "sem resposta" in _text(result)


def test_base_em_preparo():
    async def defesa_civil_teste() -> str:
        raise _background.BasePreparando("do S2ID (Defesa Civil)")

    result = _call(_guarded(defesa_civil_teste=defesa_civil_teste), "defesa_civil_teste")
    assert not result.is_error
    assert "sendo baixada em segundo plano" in _text(result)


def test_corte_preserva_fonte(monkeypatch):
    monkeypatch.setattr(_guard, "MAX_RESPONSE_CHARS", 400)

    async def camara_grande() -> str:
        return "\n".join(f"• item {i} " + "x" * 40 for i in range(50)) + "\nFonte: https://dadosabertos.camara.leg.br/"

    text = _text(_call(_guarded(camara_grande=camara_grande), "camara_grande"))
    assert len(text) <= 400
    assert "[Resposta reduzida" in text
    assert text.rstrip().endswith("Fonte: https://dadosabertos.camara.leg.br/")


# --- helpers puros --------------------------------------------------------

def test_split_docstring():
    text, args = _guard.split_docstring(
        "Busca algo.\n\nDetalhe.\n\nArgs:\n    uf: Sigla da UF.\n    ano: Ano de\n        referência.\n\nReturns:\n    Tabela."
    )
    assert text == "Busca algo.\n\nDetalhe."
    assert args == {"uf": "Sigla da UF.", "ano": "Ano de referência."}


def test_formatacao():
    assert _format.brl(1234.5) == "R$ 1.234,50"
    assert _format.inteiro("1234567") == "1.234.567"
    assert _format.mes_ano("202501") == "jan/2025"
    assert _format.rodape(10, 30, "offset=10") == "Exibindo 10 de 30. Próxima página: offset=10."
    assert _format.rodape(10, 10) == ""
    assert _format.fonte_do_tool("jurisprudencia_buscar_jurisprudencia_stj")[0] == "STJ (SCON)"
    assert _format.fonte_do_tool("tse_votacao_top_votados_cargo")[0] == "TSE"


def test_pix_validacao_e_recuo():
    with pytest.raises(ParametroInvalido):
        pix.month_filters(2025, None)
    assert pix.month_filters(2025, 1) == ["AnoMes eq 202501"]
    from datetime import datetime
    assert pix.recent_months(3, datetime(2025, 2, 10)) == ["202502", "202501", "202412"]


def test_preparar_em_segundo_plano():
    async def run():
        def lento():
            time.sleep(0.3)
            return "ok"
        with pytest.raises(_background.BasePreparando):
            await _background.preparar("teste", "de teste", lento, espera=0.05)
        await asyncio.sleep(0.4)
        return await _background.preparar("teste", "de teste", lambda: "ok2", espera=1)

    assert asyncio.run(run()) == "ok2"


def test_farmacia_paginacao(monkeypatch):
    import farmacia_popular

    rows = [(f"{i:014d}", f"Farmácia {i}", "Rua A", "Centro", "NITERÓI", "RJ") for i in range(25)]

    async def fake_data():
        return rows

    async def fake_municipio(codigo):
        return "Niterói", "RJ"

    monkeypatch.setattr(farmacia_popular, "_data", fake_data)
    monkeypatch.setattr(farmacia_popular, "municipio_por_codigo", fake_municipio)
    text = asyncio.run(farmacia_popular.formatar(codigo_municipio="3303302", limit=10, offset=10))
    assert "Farmácia 10" in text and "Farmácia 9" not in text and "Farmácia 20" not in text
    assert "Próxima página: offset=20" in text
