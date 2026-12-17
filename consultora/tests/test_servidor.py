"""Contratos da camada MCP: o que o modelo recebe ao chamar as tools (ADR 0002)."""

import asyncio
import json

import pytest
from mcp import Client

from cardapio.servidor import ConfiguracaoInvalida, caminho_do_estado, criar_servidor


def _chamar(caminho_estado, tool, argumentos=None):
    async def executar():
        async with Client(criar_servidor(caminho_estado)) as cliente:
            listadas = await cliente.list_tools()
            resultado = await cliente.call_tool(tool, argumentos or {})
            return [t.name for t in listadas.tools], resultado

    return asyncio.run(executar())


def test_consultar_estado_sem_arquivo_devolve_estado_vazio(tmp_path):
    nomes, resultado = _chamar(tmp_path / "estado.json", "consultar_estado")

    assert "consultar_estado" in nomes
    assert not resultado.is_error
    corpo = json.loads(resultado.content[0].text)
    assert corpo["aviso"] is None
    assert corpo["estado"]["orcamento_inicial"] == "80.00"
    assert corpo["estado"]["cozinha"]["utensilios"] == {}


def test_consultar_estado_com_arquivo_ilegivel_avisa(tmp_path):
    caminho = tmp_path / "estado.json"
    caminho.write_text("lixo", encoding="utf-8")

    _, resultado = _chamar(caminho, "consultar_estado")

    corpo = json.loads(resultado.content[0].text)
    assert "não pôde ser lido" in corpo["aviso"]
    assert corpo["estado"]["cozinha"]["utensilios"] == {}


@pytest.mark.parametrize(
    "ambiente",
    [{}, {"ESTADO_PATH": ""}, {"ESTADO_PATH": "${ESTADO_PATH}"}, {"ESTADO_PATH": "relativo/estado.json"}],
    ids=["ausente", "vazia", "marcador_nao_resolvido", "caminho_relativo"],
)
def test_estado_path_invalido_falha_com_mensagem_clara(ambiente):
    with pytest.raises(ConfiguracaoInvalida, match="ESTADO_PATH"):
        caminho_do_estado(ambiente)


def test_estado_path_absoluto_e_aceito(tmp_path):
    destino = tmp_path / "estado.json"

    assert caminho_do_estado({"ESTADO_PATH": str(destino)}) == destino
