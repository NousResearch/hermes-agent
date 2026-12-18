"""O lançador confere o servidor MCP antes de abrir a conversa (ADR 0002, RNF-08)."""

from types import SimpleNamespace

import pytest

import hermes_local

FALHA_DO_MCP_TEST = "\n  Testing 'cardapio'...\n\x1b[31m  ✗ Connection failed (0.4s): ESTADO_PATH não definido\x1b[0m\n"


@pytest.fixture
def chamadas(monkeypatch):
    """Troca o Hermes por um registro das chamadas. `codigos` dá a saída de cada comando."""
    feitas: list[str] = []
    codigos: dict[str, int] = {}

    def rodar(comando, **_):
        nome = " ".join(comando)
        feitas.append(nome)
        codigo = codigos.get(nome, 0)
        return SimpleNamespace(returncode=codigo, stdout=FALHA_DO_MCP_TEST if codigo else "", stderr="")

    monkeypatch.setattr(hermes_local, "preparar_config", lambda hermes_home: None)
    monkeypatch.setattr(hermes_local, "ambiente_da_consultora", lambda base: {})
    monkeypatch.setattr(hermes_local, "comando_hermes", lambda ambiente, argumentos: list(argumentos))
    monkeypatch.setattr(hermes_local.subprocess, "run", rodar)
    return SimpleNamespace(feitas=feitas, codigos=codigos)


def _main(monkeypatch, *argumentos: str) -> int:
    monkeypatch.setattr(hermes_local.sys, "argv", ["hermes_local.py", *argumentos])
    return hermes_local.main()


@pytest.mark.parametrize("argumentos", [(), ("chat",), ("chat", "-q", "oi"), ("--resume", "sessao-1")])
def test_a_conversa_so_abre_depois_de_o_servidor_responder(monkeypatch, chamadas, argumentos):
    assert _main(monkeypatch, *argumentos) == 0

    assert chamadas.feitas == ["mcp test cardapio", " ".join(argumentos)]


def test_servidor_fora_do_ar_recusa_abrir_a_conversa_e_diz_o_motivo(monkeypatch, chamadas, capsys):
    chamadas.codigos["mcp test cardapio"] = 1

    assert _main(monkeypatch) == 1

    assert chamadas.feitas == ["mcp test cardapio"]
    erro = capsys.readouterr().err
    assert "servidor" in erro
    assert "Connection failed (0.4s): ESTADO_PATH não definido" in erro
    assert "\x1b" not in erro


@pytest.mark.parametrize("argumentos", [("tools", "--summary"), ("skills", "list"), ("gateway", "stop")])
def test_os_outros_comandos_do_hermes_nao_passam_pela_checagem(monkeypatch, chamadas, argumentos):
    chamadas.codigos["mcp test cardapio"] = 1

    assert _main(monkeypatch, *argumentos) == 0

    assert chamadas.feitas == [" ".join(argumentos)]


def test_checagem_que_nao_termina_tambem_recusa(monkeypatch, chamadas, capsys):
    def estourar(comando, **_):
        raise hermes_local.subprocess.TimeoutExpired(comando, 1)

    monkeypatch.setattr(hermes_local.subprocess, "run", estourar)

    assert _main(monkeypatch) == 1
    assert "não respondeu" in capsys.readouterr().err
