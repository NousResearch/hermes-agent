"""Servidor MCP `cardapio`: camada fina sobre o núcleo (ADR 0002).

Valida a entrada, chama o núcleo e devolve JSON. Nenhuma regra de negócio mora aqui.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from cardapio.cozinha import descrever_cozinha, descrever_registro, registrar_respostas
from cardapio.despensa import Despensa, corrigir_item, descrever_item, descrever_pendencias, montar_despensa
from cardapio.despensa import informar_embalagem as nucleo_informar_embalagem
from cardapio.erros import EntradaInvalida, ErroDeDominio, PlanilhaInvalida
from cardapio.estado import carregar, gravar
from cardapio.planilha import ler_planilha

NOME_SERVIDOR = "cardapio"
VAR_ESTADO = "ESTADO_PATH"
VAR_DESPENSA = "DESPENSA_XLSX"
TOOL_LEITURA = "ler_despensa"
# O Hermes repassa `${VAR}` literal quando a variável não está definida (ADR 0002).
MARCADOR_NAO_RESOLVIDO = "${"


class ConfiguracaoInvalida(RuntimeError):
    pass


def caminho_do_estado(ambiente: dict[str, str]) -> Path:
    valor = ambiente.get(VAR_ESTADO, "").strip()
    if not valor or valor.startswith(MARCADOR_NAO_RESOLVIDO):
        raise ConfiguracaoInvalida(
            f"A variável {VAR_ESTADO} não está definida. Preencha-a no .env do HERMES_HOME "
            "com o caminho absoluto do arquivo de estado."
        )
    caminho = Path(valor)
    if not caminho.is_absolute():
        raise ConfiguracaoInvalida(f"{VAR_ESTADO} precisa ser um caminho absoluto; veio '{valor}'.")
    return caminho


def caminho_da_despensa(ambiente: dict[str, str]) -> Path | None:
    """Caminho padrão da planilha. Sem ele o servidor sobe e a tool pede o caminho a ela (RNF-08)."""
    valor = ambiente.get(VAR_DESPENSA, "").strip()
    if not valor or valor.startswith(MARCADOR_NAO_RESOLVIDO):
        return None
    return Path(valor)


def _planilha_a_ler(indicada: str | None, padrao: Path | None) -> Path:
    if indicada and indicada.strip():
        caminho = Path(indicada.strip()).expanduser()
        if not caminho.is_absolute():
            raise PlanilhaInvalida(f"Preciso do caminho completo da planilha, desde a pasta inicial; veio '{indicada}'.")
        return caminho
    if padrao is None:
        raise PlanilhaInvalida("Não há caminho padrão da planilha configurado. Peça a ela o caminho completo do arquivo.")
    return padrao


def _resposta_da_despensa(despensa: Despensa | None, **campos: Any) -> dict[str, Any]:
    itens = despensa.itens if despensa else ()
    return {
        "erro": None,
        "aviso": None,
        **campos,
        "origem": despensa.origem if despensa else None,
        "itens": [descrever_item(item) for item in itens],
        "pendencias": [p for item in itens for p in descrever_pendencias(item)],
    }


def _resposta_do_item(despensa: Despensa | None, ingrediente: str, **campos: Any) -> dict[str, Any]:
    itens = despensa.itens if despensa else ()
    return {
        "erro": None,
        "aviso": None,
        **campos,
        "item": descrever_item(despensa.item(ingrediente)) if despensa else None,
        "pendencias": [p for item in itens for p in descrever_pendencias(item)],
    }


def criar_servidor(caminho_estado: Path, planilha_padrao: Path | None = None) -> MCPServer:
    servidor = MCPServer(
        NOME_SERVIDOR,
        instructions="Contas e estado da consultora de cardápio da Dona Maria.",
    )

    def alterar_item(ingrediente: str, alterar: Callable[[Despensa], Despensa]) -> dict[str, Any]:
        """Carrega, altera em memória, grava e devolve o item (ADR 0003, regra 1)."""
        carga = carregar(caminho_estado)
        try:
            if carga.estado.despensa is None:
                raise EntradaInvalida(f"A despensa ainda não foi lida. Chame {TOOL_LEITURA} primeiro.")
            despensa = alterar(carga.estado.despensa)
        except ErroDeDominio as erro:
            return _resposta_do_item(None, ingrediente, erro=str(erro), aviso=carga.aviso)
        gravar(caminho_estado, carga.estado.com_despensa(despensa))
        return _resposta_do_item(despensa, ingrediente, aviso=carga.aviso)

    @servidor.tool()
    def consultar_estado() -> dict[str, Any]:
        """Devolve tudo o que já está registrado: cozinha, despensa, pratos e orçamento.

        Use no começo de cada conversa, para retomar de onde parou, e sempre que
        ela perguntar o que você já sabe. Item da cozinha que não aparece em
        `estado.cozinha` ainda não foi respondido: não trate como "tem". Nos
        quatro grupos, `tem` quer dizer que ela tem o equipamento, domina a
        técnica ou conta com aquela condição; `nao_tem`, que não.
        `estado.despensa` nulo quer dizer que a planilha ainda não foi lida; para
        ver a despensa com os custos, use `ler_despensa`.
        Se `aviso` vier preenchido, conte a ela o que aconteceu.
        """
        carga = carregar(caminho_estado)
        return {"estado": carga.estado.model_dump(mode="json"), "aviso": carga.aviso}

    @servidor.tool()
    def ler_despensa(caminho: str | None = None, substituir: bool = False) -> dict[str, Any]:
        """Lê a planilha da despensa e devolve cada ingrediente com estoque, preço pago e custo unitário.

        Na primeira vez lê o arquivo e guarda a despensa. Depois devolve a
        despensa guardada, com o que ela já corrigiu, sem reler o arquivo.
        - `caminho`: só quando ela disser que a planilha está em outro lugar (caminho completo).
        - `substituir`: `true` apaga a despensa guardada e lê o arquivo de novo. Só a pedido dela.
        `itens[].conta` mostra de onde saiu o custo unitário; repasse os valores como vieram.
        `pendencias` lista o que precisa ser resolvido com ela, e como. Item com
        pendência não tem custo e não entra em nenhuma conta.
        Se `erro` vier preenchido, nada foi lido: conte a ela e siga o que a mensagem pede.
        """
        carga = carregar(caminho_estado)
        guardada = carga.estado.despensa
        if guardada is not None and not substituir:
            return _resposta_da_despensa(guardada, aviso=carga.aviso, ja_estava_registrada=True)
        try:
            despensa = montar_despensa(ler_planilha(_planilha_a_ler(caminho, planilha_padrao)))
        except ErroDeDominio as erro:
            return _resposta_da_despensa(None, erro=str(erro), aviso=carga.aviso, ja_estava_registrada=guardada is not None)
        gravar(caminho_estado, carga.estado.com_despensa(despensa))
        return _resposta_da_despensa(despensa, aviso=carga.aviso, ja_estava_registrada=False)

    @servidor.tool()
    def informar_embalagem(ingrediente: str, tamanho: str | None = None, usa_por_unidade: bool = False) -> dict[str, Any]:
        """Registra a resposta dela sobre um ingrediente que está em `un`, sem peso nem volume.

        Passe só uma das duas respostas:
        - `tamanho`: o peso ou o volume de cada embalagem, como ela disse: "1 kg", "500 g", "400 ml".
        - `usa_por_unidade`: `true` quando ela usa o ingrediente contando unidades (ovo, por exemplo).
        Nunca preencha com um tamanho que ela não disse. `ingrediente` é o nome como aparece na despensa.
        Devolve o item atualizado, com a conta do custo, e as pendências que restam.
        """
        return alterar_item(ingrediente, lambda d: nucleo_informar_embalagem(d, ingrediente, tamanho, usa_por_unidade))

    @servidor.tool()
    def corrigir_item_da_despensa(
        ingrediente: str, quantidade_em_estoque: str, quantidade_comprada: str, unidade: str, preco_pago: str,
    ) -> dict[str, Any]:
        """Troca os valores de um ingrediente pelos que ela informou, para resolver uma inconsistência da planilha.

        Todos os valores vêm dela, como ela disse:
        - `quantidade_em_estoque`: quanto ela tem hoje, por exemplo "2,5".
        - `quantidade_comprada` e `preco_pago`: quanto comprou e quanto pagou por essa compra, por exemplo "5" e "24,90".
        - `unidade`: a unidade das duas quantidades: "kg", "g", "L", "ml", "un" ou embalagem com tamanho, como "un 500g".
        A planilha dela não é alterada; a correção fica guardada na despensa.
        Devolve o item atualizado e as pendências que restam. Com `erro`, nada foi gravado.
        """
        return alterar_item(
            ingrediente,
            lambda d: corrigir_item(d, ingrediente, quantidade_em_estoque, quantidade_comprada, unidade, preco_pago),
        )

    @servidor.tool()
    def registrar_cozinha(respostas: list[dict[str, Any]]) -> dict[str, Any]:
        """Grava o que ela disse sobre a cozinha, ou corrige uma resposta que ela deu antes.

        Chame no mesmo turno em que ela contar, com todos os itens da fala de uma vez.
        Cada entrada de `respostas` tem três campos:
        - `grupo`: `utensilios` (utensílios e equipamentos: fogão e bocas, forno, panela de
          pressão, liquidificador), `tecnicas` (técnicas e habilidades: massa fresca, béchamel,
          ponto de carne), `gas_energia` (gás e energia) ou `geladeira_tempo` (espaço de
          geladeira e de freezer, tempo que ela tem por cozinhada).
        - `item`: o nome curto do equipamento, da técnica ou da condição, com o detalhe que ela
          deu: "fogão de 4 bocas", "até 2 horas de fogo por dia". Antes de criar um nome, veja
          em `consultar_estado` se o item já existe e use o mesmo.
        - `resposta`: `tem` (tem, domina, dá conta), `nao_tem` (não tem, não domina) ou
          `nao_respondido` (ela voltou atrás ou não sabe dizer; apaga a resposta).
        Registre só o que ela disse. Não deduza um item de outro: ter fogão não diz nada do forno.
        Devolve `registradas`, com a `resposta_anterior` de cada item (diferente de
        `nao_respondido` quando foi uma correção), e a `cozinha` inteira como ficou.
        Com `erro`, nada foi gravado.
        """
        carga = carregar(caminho_estado)
        try:
            cozinha, registros = registrar_respostas(carga.estado.cozinha, respostas)
        except ErroDeDominio as erro:
            return {"erro": str(erro), "aviso": carga.aviso, "registradas": [], "cozinha": descrever_cozinha(carga.estado.cozinha)}
        gravar(caminho_estado, carga.estado.com_cozinha(cozinha))
        return {
            "erro": None,
            "aviso": carga.aviso,
            "registradas": [descrever_registro(r) for r in registros],
            "cozinha": descrever_cozinha(cozinha),
        }

    return servidor


def main() -> None:
    ambiente = dict(os.environ)
    criar_servidor(caminho_do_estado(ambiente), caminho_da_despensa(ambiente)).run("stdio")


if __name__ == "__main__":
    main()
