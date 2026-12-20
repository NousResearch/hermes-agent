"""Contratos da camada MCP: o que o modelo recebe ao chamar as tools (ADR 0002)."""

import asyncio
import json

import pytest
from mcp import Client

from cardapio.servidor import ConfiguracaoInvalida, caminho_da_despensa, caminho_do_estado, criar_servidor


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


# --- despensa (fatia 1) ------------------------------------------------------------------


def _tool(caminho_estado, despensa, tool, argumentos=None):
    async def executar():
        async with Client(criar_servidor(caminho_estado, despensa)) as cliente:
            resultado = await cliente.call_tool(tool, argumentos or {})
            assert not resultado.is_error
            return json.loads(resultado.content[0].text)

    return asyncio.run(executar())


def _estado_em_disco(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def test_servidor_expoe_as_tools_da_despensa(tmp_path):
    nomes, _ = _chamar(tmp_path / "estado.json", "consultar_estado")

    assert {"ler_despensa", "informar_embalagem", "corrigir_item_da_despensa"} <= set(nomes)


def test_ler_despensa_devolve_os_itens_e_copia_para_o_estado(tmp_path, planilha_real):
    estado = tmp_path / "estado.json"

    corpo = _tool(estado, planilha_real, "ler_despensa")

    assert corpo["erro"] is None
    assert corpo["ja_estava_registrada"] is False
    assert len(corpo["itens"]) == 37
    arroz = next(i for i in corpo["itens"] if i["ingrediente"] == "Arroz branco tipo 1")
    assert arroz["conta"] == "R$ 24,90 ÷ 5 kg = R$ 4,98 por kg"
    assert [p["ingrediente"] for p in corpo["pendencias"]] == ["Ovos", "Cobertura de chocolate"]
    assert len(_estado_em_disco(estado)["despensa"]["itens"]) == 37


def test_segunda_leitura_devolve_o_que_esta_no_estado_sem_reler(tmp_path, planilha_real, criar_planilha):
    estado = tmp_path / "estado.json"
    _tool(estado, planilha_real, "ler_despensa")
    _tool(estado, planilha_real, "informar_embalagem", {"ingrediente": "Cobertura de chocolate", "tamanho": "1 kg"})
    outra = criar_planilha(despensa=[("Arroz", 5, "kg")], precos=[("Arroz", 5, "kg", 24.9)])

    corpo = _tool(estado, planilha_real, "ler_despensa", {"caminho": str(outra)})

    assert corpo["ja_estava_registrada"] is True
    assert len(corpo["itens"]) == 37
    assert [p["ingrediente"] for p in corpo["pendencias"]] == ["Ovos"]


def test_substituir_troca_a_despensa_pela_planilha_indicada(tmp_path, planilha_real, criar_planilha):
    estado = tmp_path / "estado.json"
    _tool(estado, planilha_real, "ler_despensa")
    outra = criar_planilha(despensa=[("Arroz", 5, "kg")], precos=[("Arroz", 5, "kg", 24.9)])

    corpo = _tool(estado, planilha_real, "ler_despensa", {"caminho": str(outra), "substituir": True})

    assert [i["ingrediente"] for i in corpo["itens"]] == ["Arroz"]
    assert len(_estado_em_disco(estado)["despensa"]["itens"]) == 1


def test_planilha_que_nao_existe_devolve_erro_e_nao_grava_nada(tmp_path):
    estado = tmp_path / "estado.json"

    corpo = _tool(estado, tmp_path / "sumiu.xlsx", "ler_despensa")

    assert "sumiu.xlsx" in corpo["erro"]
    assert corpo["itens"] == []
    assert not estado.exists()


def test_sem_caminho_padrao_configurado_o_erro_pede_o_caminho(tmp_path):
    corpo = _tool(tmp_path / "estado.json", None, "ler_despensa")

    assert "caminho" in corpo["erro"]


def test_caminho_relativo_indicado_na_conversa_e_recusado(tmp_path, planilha_real):
    corpo = _tool(tmp_path / "estado.json", planilha_real, "ler_despensa", {"caminho": "despensa.xlsx"})

    assert "completo" in corpo["erro"]


def test_informar_embalagem_grava_e_devolve_a_conta(tmp_path, planilha_real):
    estado = tmp_path / "estado.json"
    _tool(estado, planilha_real, "ler_despensa")

    corpo = _tool(estado, planilha_real, "informar_embalagem", {"ingrediente": "Cobertura de chocolate", "tamanho": "1 kg"})

    assert corpo["erro"] is None
    assert corpo["item"]["conta"] == "R$ 79,90 ÷ 1 kg = R$ 79,90 por kg"
    assert [p["ingrediente"] for p in corpo["pendencias"]] == ["Ovos"]
    gravado = next(i for i in _estado_em_disco(estado)["despensa"]["itens"] if i["ingrediente"] == "Cobertura de chocolate")
    assert (gravado["unidade_base"], gravado["quantidade"], gravado["pendencias"]) == ("kg", "1", [])


def test_resposta_invalida_devolve_erro_e_o_estado_fica_igual(tmp_path, planilha_real):
    estado = tmp_path / "estado.json"
    _tool(estado, planilha_real, "ler_despensa")
    antes = estado.read_bytes()

    corpo = _tool(estado, planilha_real, "informar_embalagem", {"ingrediente": "Cobertura de chocolate", "tamanho": "grande"})

    assert "grande" in corpo["erro"]
    assert corpo["item"] is None
    assert estado.read_bytes() == antes


def test_tool_de_item_sem_despensa_lida_pede_a_leitura(tmp_path, planilha_real):
    corpo = _tool(tmp_path / "estado.json", planilha_real, "informar_embalagem", {"ingrediente": "Ovos", "usa_por_unidade": True})

    assert "ler_despensa" in corpo["erro"]


def test_corrigir_item_grava_os_valores_dela(tmp_path, planilha_real):
    estado = tmp_path / "estado.json"
    _tool(estado, planilha_real, "ler_despensa")

    corpo = _tool(estado, planilha_real, "corrigir_item_da_despensa", {
        "ingrediente": "Arroz branco tipo 1", "quantidade_em_estoque": "2,5",
        "quantidade_comprada": "5", "unidade": "kg", "preco_pago": "24,90",
    })

    assert corpo["erro"] is None
    assert corpo["item"]["em_estoque"] == "2,5 kg"
    assert corpo["item"]["custo_unitario"] == "R$ 4,98 por kg"


def test_estado_ilegivel_vira_aviso_na_resposta_da_despensa(tmp_path, planilha_real):
    estado = tmp_path / "estado.json"
    estado.write_text("lixo", encoding="utf-8")

    corpo = _tool(estado, planilha_real, "ler_despensa")

    assert "não pôde ser lido" in corpo["aviso"]
    assert len(corpo["itens"]) == 37


@pytest.mark.parametrize("ambiente", [{}, {"DESPENSA_XLSX": ""}, {"DESPENSA_XLSX": "${DESPENSA_XLSX}"}])
def test_despensa_xlsx_ausente_nao_impede_o_servidor_de_subir(ambiente):
    assert caminho_da_despensa(ambiente) is None


def test_despensa_xlsx_definida_vira_caminho(tmp_path):
    assert caminho_da_despensa({"DESPENSA_XLSX": str(tmp_path / "d.xlsx")}) == tmp_path / "d.xlsx"


# --- cozinha (fatia 2) -------------------------------------------------------------------

FORNO_NAO = {"grupo": "utensilios", "item": "forno", "resposta": "nao_tem"}
FOGAO_SIM = {"grupo": "utensilios", "item": "fogão de 4 bocas", "resposta": "tem"}
MASSA_SIM = {"grupo": "tecnicas", "item": "massa fresca", "resposta": "tem"}


def test_servidor_expoe_as_cinco_tools(tmp_path):
    nomes, _ = _chamar(tmp_path / "estado.json", "consultar_estado")

    assert set(nomes) == {
        "consultar_estado", "ler_despensa", "informar_embalagem", "corrigir_item_da_despensa", "registrar_cozinha",
    }


def test_registrar_cozinha_grava_no_estado_e_devolve_o_que_ficou(tmp_path):
    estado = tmp_path / "estado.json"

    corpo = _tool(estado, None, "registrar_cozinha", {"respostas": [FORNO_NAO, FOGAO_SIM, MASSA_SIM]})

    assert corpo["erro"] is None
    assert [(r["item"], r["resposta"], r["resposta_anterior"]) for r in corpo["registradas"]] == [
        ("forno", "nao_tem", "nao_respondido"),
        ("fogão de 4 bocas", "tem", "nao_respondido"),
        ("massa fresca", "tem", "nao_respondido"),
    ]
    utensilios = corpo["cozinha"][0]
    assert (utensilios["tem"], utensilios["nao_tem"]) == (["fogão de 4 bocas"], ["forno"])
    assert _estado_em_disco(estado)["cozinha"] == {
        "utensilios": {"forno": "nao_tem", "fogão de 4 bocas": "tem"},
        "tecnicas": {"massa fresca": "tem"},
        "gas_energia": {},
        "geladeira_tempo": {},
    }


def test_resposta_da_cozinha_sobrevive_a_um_servidor_novo(tmp_path):
    """Retomada (CA-23c, RNF-05): outro processo, mesmo arquivo, mesma resposta."""
    estado = tmp_path / "estado.json"
    _tool(estado, None, "registrar_cozinha", {"respostas": [FORNO_NAO]})

    corpo = _tool(estado, None, "consultar_estado")

    assert corpo["estado"]["cozinha"]["utensilios"] == {"forno": "nao_tem"}
    assert corpo["aviso"] is None


def test_correcao_da_cozinha_devolve_a_resposta_anterior(tmp_path):
    estado = tmp_path / "estado.json"
    _tool(estado, None, "registrar_cozinha", {"respostas": [FORNO_NAO]})

    corpo = _tool(estado, None, "registrar_cozinha", {"respostas": [{**FORNO_NAO, "resposta": "tem"}]})

    assert corpo["registradas"] == [
        {"grupo": "utensilios", "item": "forno", "resposta": "tem", "resposta_anterior": "nao_tem"},
    ]
    assert _estado_em_disco(estado)["cozinha"]["utensilios"] == {"forno": "tem"}


def test_resposta_invalida_da_cozinha_devolve_erro_e_o_estado_fica_igual(tmp_path):
    estado = tmp_path / "estado.json"
    _tool(estado, None, "registrar_cozinha", {"respostas": [FORNO_NAO]})
    antes = estado.read_bytes()

    corpo = _tool(estado, None, "registrar_cozinha", {"respostas": [FOGAO_SIM, {**MASSA_SIM, "resposta": "talvez"}]})

    assert "talvez" in corpo["erro"]
    assert corpo["registradas"] == []
    assert corpo["cozinha"][0]["nao_tem"] == ["forno"]
    assert estado.read_bytes() == antes


def test_resposta_invalida_com_estado_vazio_nao_cria_o_arquivo(tmp_path):
    estado = tmp_path / "estado.json"

    corpo = _tool(estado, None, "registrar_cozinha", {"respostas": []})

    assert corpo["erro"]
    assert not estado.exists()


def test_registrar_cozinha_nao_mexe_na_despensa(tmp_path, planilha_real):
    estado = tmp_path / "estado.json"
    _tool(estado, planilha_real, "ler_despensa")
    despensa_antes = _estado_em_disco(estado)["despensa"]

    _tool(estado, planilha_real, "registrar_cozinha", {"respostas": [FORNO_NAO]})

    assert _estado_em_disco(estado)["despensa"] == despensa_antes


def test_estado_ilegivel_vira_aviso_na_resposta_da_cozinha(tmp_path):
    estado = tmp_path / "estado.json"
    estado.write_text("lixo", encoding="utf-8")

    corpo = _tool(estado, None, "registrar_cozinha", {"respostas": [FORNO_NAO]})

    assert "não pôde ser lido" in corpo["aviso"]
    assert _estado_em_disco(estado)["cozinha"]["utensilios"] == {"forno": "nao_tem"}
