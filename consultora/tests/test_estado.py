"""Contratos do armazenamento do estado (ADR 0003, RNF-05, RNF-05a, RNF-01b)."""

import json
import os
from datetime import datetime
from decimal import Decimal

import pytest

from cardapio import estado as mod
from cardapio.cozinha import Resposta
from cardapio.estado import Estado, carregar, gravar

AGORA = datetime(2026, 12, 16, 10, 30, 0)


def test_arquivo_inexistente_vira_estado_vazio(tmp_path):
    carga = carregar(tmp_path / "estado.json")

    assert carga.estado == Estado()
    assert carga.aviso is None


def test_estado_vazio_tem_orcamento_cheio_e_nada_respondido():
    vazio = Estado()

    assert vazio.orcamento_inicial == Decimal("80.00")
    for grupo in ("utensilios", "tecnicas", "gas_energia", "geladeira_tempo"):
        assert getattr(vazio.cozinha, grupo) == {}


def test_json_invalido_vira_estado_vazio_e_preserva_o_arquivo(tmp_path):
    caminho = tmp_path / "estado.json"
    caminho.write_text("{isto nao e json", encoding="utf-8")

    carga = carregar(caminho, agora=AGORA)

    assert carga.estado == Estado()
    assert carga.aviso
    assert not caminho.exists()
    preservado = tmp_path / "estado.ilegivel-20261216-103000.json"
    assert preservado.read_text(encoding="utf-8") == "{isto nao e json"


@pytest.mark.parametrize(
    "conteudo",
    [
        {"versao_schema": 999},
        {"versao_schema": 1, "campo_desconhecido": True},
        {"versao_schema": 1, "cozinha": {"utensilios": {"forno": "talvez"}}},
        {"versao_schema": 1, "orcamento_inicial": 80.0},
        ["lista", "no", "lugar", "de", "objeto"],
    ],
    ids=["versao_antiga", "campo_extra", "valor_fora_dos_tres", "dinheiro_em_float", "nao_e_objeto"],
)
def test_json_fora_do_schema_e_ilegivel(tmp_path, conteudo):
    caminho = tmp_path / "estado.json"
    caminho.write_text(json.dumps(conteudo), encoding="utf-8")

    carga = carregar(caminho, agora=AGORA)

    assert carga.estado == Estado()
    assert carga.aviso
    assert (tmp_path / "estado.ilegivel-20261216-103000.json").exists()


def test_gravar_e_carregar_devolve_o_mesmo_estado(tmp_path):
    caminho = tmp_path / "estado.json"
    original = Estado().com_resposta("utensilios", "forno", Resposta.NAO_TEM)

    gravar(caminho, original)

    assert carregar(caminho).estado == original


def test_com_resposta_nao_altera_o_estado_de_origem():
    origem = Estado()

    origem.com_resposta("tecnicas", "massa fresca", Resposta.TEM)

    assert origem == Estado()


def test_dinheiro_vai_para_o_json_como_texto_decimal(tmp_path):
    caminho = tmp_path / "estado.json"

    gravar(caminho, Estado())

    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    assert bruto["orcamento_inicial"] == "80.00"


def test_gravar_cria_a_pasta_que_falta(tmp_path):
    caminho = tmp_path / "pasta" / "nova" / "estado.json"

    gravar(caminho, Estado())

    assert carregar(caminho).estado == Estado()


def test_gravacao_interrompida_deixa_o_arquivo_anterior_intacto(tmp_path, monkeypatch):
    caminho = tmp_path / "estado.json"
    gravar(caminho, Estado())
    antes = caminho.read_bytes()

    def falha(origem, destino):
        raise OSError("disco cheio")

    monkeypatch.setattr(mod.os, "replace", falha)
    novo = Estado().com_resposta("utensilios", "forno", Resposta.TEM)

    with pytest.raises(OSError):
        gravar(caminho, novo)

    assert caminho.read_bytes() == antes
    assert os.listdir(tmp_path) == ["estado.json"]


# --- despensa no estado (fatia 1) --------------------------------------------------------


def _despensa_real(planilha_real):
    from cardapio.despensa import montar_despensa
    from cardapio.planilha import ler_planilha

    return montar_despensa(ler_planilha(planilha_real))


def test_estado_vazio_nao_tem_despensa():
    assert Estado().despensa is None


def test_estado_da_fatia_0_continua_legivel(tmp_path):
    caminho = tmp_path / "estado.json"
    caminho.write_text(json.dumps({"versao_schema": 1, "orcamento_inicial": "80.00", "cozinha": {}}), encoding="utf-8")

    carga = carregar(caminho)

    assert carga.aviso is None
    assert carga.estado.despensa is None


def test_despensa_gravada_volta_igual_e_em_texto_decimal(tmp_path, planilha_real):
    caminho = tmp_path / "estado.json"
    original = Estado().com_despensa(_despensa_real(planilha_real))

    gravar(caminho, original)

    assert carregar(caminho).estado == original
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    cobertura = next(i for i in bruto["despensa"]["itens"] if i["ingrediente"] == "Cobertura de chocolate")
    assert cobertura["preco_pago"] == "79.90"
    assert cobertura["pendencias"][0]["tipo"] == "sem_gramatura"
    assert "custo_unitario" not in cobertura


def test_numero_em_ponto_flutuante_na_despensa_torna_o_arquivo_ilegivel(tmp_path, planilha_real):
    caminho = tmp_path / "estado.json"
    gravar(caminho, Estado().com_despensa(_despensa_real(planilha_real)))
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    bruto["despensa"]["itens"][0]["preco_pago"] = 24.9
    caminho.write_text(json.dumps(bruto), encoding="utf-8")

    carga = carregar(caminho, agora=AGORA)

    assert carga.estado == Estado()
    assert carga.aviso


# --- cozinha no estado (fatia 2) ---------------------------------------------------------


def test_resposta_da_cozinha_vai_para_o_json_como_um_dos_tres_valores(tmp_path):
    caminho = tmp_path / "estado.json"

    gravar(caminho, Estado().com_resposta("utensilios", "forno", Resposta.NAO_TEM))

    assert json.loads(caminho.read_text(encoding="utf-8"))["cozinha"]["utensilios"] == {"forno": "nao_tem"}


def test_com_resposta_preserva_a_despensa(planilha_real):
    com_despensa = Estado().com_despensa(_despensa_real(planilha_real))

    novo = com_despensa.com_resposta("tecnicas", "massa fresca", Resposta.TEM)

    assert novo.despensa == com_despensa.despensa
    assert novo.cozinha.resposta("tecnicas", "massa fresca") is Resposta.TEM
