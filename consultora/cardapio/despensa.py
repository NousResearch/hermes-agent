"""Despensa: a planilha conferida, com custo unitário e pendências (CA-02 a CA-03).

Funções puras: recebem as linhas da planilha ou a despensa atual e devolvem uma
despensa nova. Um item com pendência não tem custo unitário e não entra em conta
nenhuma até ela resolver (CA-02c, CA-03).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict

from cardapio.decimais import Dec, ValorInvalido, dinheiro, formatar_numero, formatar_reais, quantidade, sem_zeros_a_direita
from cardapio.erros import EntradaInvalida
from cardapio.planilha import ABA_DESPENSA, ABA_PRECOS, Linha, Planilha
from cardapio.unidades import Base, Unidade, UnidadeDesconhecida, interpretar_tamanho, interpretar_unidade

_CONFIG = ConfigDict(frozen=True, extra="forbid")
ONDE_ELA_INFORMOU = "resposta dela"
TOOL_EMBALAGEM = "informar_embalagem"
TOOL_CORRECAO = "corrigir_item_da_despensa"


class ItemDesconhecido(EntradaInvalida):
    pass


class TipoPendencia(str, Enum):
    AUSENTE_NA_DESPENSA = "ausente_na_despensa"
    AUSENTE_EM_PRECOS = "ausente_em_precos"
    UNIDADES_DIFERENTES = "unidades_diferentes"
    UNIDADE_NAO_INTERPRETADA = "unidade_nao_interpretada"
    QUANTIDADE_INVALIDA = "quantidade_invalida"
    PRECO_INVALIDO = "preco_invalido"
    CELULA_VAZIA = "celula_vazia"
    VALOR_NAO_NUMERICO = "valor_nao_numerico"
    DUPLICADO = "duplicado"
    SEM_GRAMATURA = "sem_gramatura"


NAO_POSITIVO = {
    TipoPendencia.QUANTIDADE_INVALIDA: "quantidade zero ou negativa",
    TipoPendencia.PRECO_INVALIDO: "preço zero ou negativo",
}
COMO_RESOLVER_GRAMATURA = (
    f"Pergunte a ela o peso ou o volume da embalagem, ou se ela usa por unidade (como ovo), e registre com {TOOL_EMBALAGEM}."
)
COMO_RESOLVER_VALORES = (
    f"Conte a ela o que há de errado, pergunte os valores certos e registre com {TOOL_CORRECAO}."
)


class Pendencia(BaseModel):
    model_config = _CONFIG

    tipo: TipoPendencia
    descricao: str


class ItemDespensa(BaseModel):
    """Um ingrediente, com as quantidades já na unidade base. Campo sem valor é `None`."""

    model_config = _CONFIG

    ingrediente: str
    # Estoque como está escrito na planilha, para ela reconhecer: "1 balde 2kg" (RNF-03).
    na_planilha: str | None = None
    unidade_base: Base | None = None
    quantidade: Dec | None = None
    quantidade_comprada: Dec | None = None
    preco_pago: Dec | None = None
    # Preenchido quando o valor veio de uma resposta dela, e não da planilha (RNF-03).
    confirmacao: str | None = None
    pendencias: tuple[Pendencia, ...] = ()

    @property
    def utilizavel(self) -> bool:
        return not self.pendencias

    def custo_unitario(self) -> Decimal | None:
        """Preço pago ÷ quantidade comprada (CA-02), sem arredondar. `None` enquanto houver pendência."""
        if not self.utilizavel or self.preco_pago is None or self.quantidade_comprada is None:
            return None
        return self.preco_pago / self.quantidade_comprada


class Despensa(BaseModel):
    model_config = _CONFIG

    origem: str
    itens: tuple[ItemDespensa, ...]

    def item(self, nome: str) -> ItemDespensa:
        procurado = _chave(nome)
        for item in self.itens:
            if _chave(item.ingrediente) == procurado:
                return item
        raise ItemDesconhecido(f"Não há '{nome}' na despensa. Use o nome como aparece na lista da despensa.")

    def com_item(self, novo: ItemDespensa) -> Despensa:
        itens = tuple(novo if _chave(i.ingrediente) == _chave(novo.ingrediente) else i for i in self.itens)
        return self.model_copy(update={"itens": itens})


@dataclass(frozen=True)
class _Lado:
    """Uma das duas abas de um ingrediente, já interpretada."""

    quantidade: Decimal | None
    unidade: Unidade | None
    texto_da_unidade: str
    onde: str
    pendencias: tuple[Pendencia, ...]


def _chave(nome: str) -> str:
    return " ".join(nome.split()).casefold()


def _vazio(valor: object) -> bool:
    return valor is None or (isinstance(valor, str) and not valor.strip())


def _numero(valor: object, campo: str, onde: str, converter: Any, tipo: TipoPendencia) -> tuple[Decimal | None, tuple[Pendencia, ...]]:
    if _vazio(valor):
        return None, (Pendencia(tipo=TipoPendencia.CELULA_VAZIA, descricao=f"{campo} em branco ({onde})"),)
    try:
        numero = converter(valor)
    except ValorInvalido:
        return None, (Pendencia(tipo=TipoPendencia.VALOR_NAO_NUMERICO, descricao=f"{campo} '{valor}' não é um número ({onde})"),)
    if numero <= 0:
        return None, (Pendencia(tipo=tipo, descricao=f"{NAO_POSITIVO[tipo]}: {valor} ({onde})"),)
    return numero, ()


def _interpretar_lado(linha: Linha) -> _Lado:
    valor, pendencias = _numero(linha.quantidade, "quantidade", linha.onde, quantidade, TipoPendencia.QUANTIDADE_INVALIDA)
    unidade = None
    if _vazio(linha.unidade):
        pendencias += (Pendencia(tipo=TipoPendencia.CELULA_VAZIA, descricao=f"unidade em branco ({linha.onde})"),)
    else:
        try:
            unidade = interpretar_unidade(linha.unidade)
        except UnidadeDesconhecida:
            descricao = f"não entendi a unidade '{linha.unidade}' ({linha.onde})"
            pendencias += (Pendencia(tipo=TipoPendencia.UNIDADE_NAO_INTERPRETADA, descricao=descricao),)
    return _Lado(valor, unidade, str(linha.unidade or ""), linha.onde, pendencias)


def _base_comum(lados: tuple[_Lado, ...]) -> tuple[Base | None, tuple[Pendencia, ...]]:
    """A unidade base do item, quando as abas concordam."""
    conhecidos = [lado for lado in lados if lado.unidade is not None]
    bases = {lado.unidade.base for lado in conhecidos}
    if len(bases) > 1:
        divergencia = " e ".join(f"'{lado.texto_da_unidade}' ({lado.onde})" for lado in conhecidos)
        return None, (Pendencia(tipo=TipoPendencia.UNIDADES_DIFERENTES, descricao=f"as unidades não batem: {divergencia}"),)
    if not bases:
        return None, ()
    base = bases.pop()
    if any(lado.unidade.sem_gramatura for lado in conhecidos):
        descricao = "está em unidades ('un'), sem peso nem volume: não dá para saber o custo por quilo ou por litro"
        return base, (Pendencia(tipo=TipoPendencia.SEM_GRAMATURA, descricao=descricao),)
    return base, ()


def _na_base(lado: _Lado | None, base: Base | None) -> Decimal | None:
    if lado is None or base is None or lado.quantidade is None or lado.unidade is None:
        return None
    return sem_zeros_a_direita(lado.quantidade * lado.unidade.fator)


def _como_escrito(linha: Linha) -> str:
    try:
        numero = formatar_numero(quantidade(linha.quantidade))
    except ValorInvalido:
        numero = "" if _vazio(linha.quantidade) else str(linha.quantidade)
    return f"{numero} {'' if _vazio(linha.unidade) else linha.unidade}".strip()


def _montar_item(nome: str, estoque: tuple[Linha, ...], compra: tuple[Linha, ...]) -> ItemDespensa:
    repetidas = [linha.onde for grupo in (estoque, compra) if len(grupo) > 1 for linha in grupo]
    if repetidas:
        descricao = f"aparece mais de uma vez ({'; '.join(repetidas)})"
        return ItemDespensa(ingrediente=nome, pendencias=(Pendencia(tipo=TipoPendencia.DUPLICADO, descricao=descricao),))
    pendencias: tuple[Pendencia, ...] = ()
    if not estoque:
        descricao = f"está na aba {ABA_PRECOS} e não está na aba {ABA_DESPENSA}: não sei quanto há em estoque"
        pendencias += (Pendencia(tipo=TipoPendencia.AUSENTE_NA_DESPENSA, descricao=descricao),)
    if not compra:
        descricao = f"está na aba {ABA_DESPENSA} e não está na aba {ABA_PRECOS}: não sei quanto custou"
        pendencias += (Pendencia(tipo=TipoPendencia.AUSENTE_EM_PRECOS, descricao=descricao),)
    lado_estoque = _interpretar_lado(estoque[0]) if estoque else None
    lado_compra = _interpretar_lado(compra[0]) if compra else None
    preco, pendencias_do_preco = (
        _numero(compra[0].preco, "preço", compra[0].onde, dinheiro, TipoPendencia.PRECO_INVALIDO) if compra else (None, ())
    )
    lados = tuple(lado for lado in (lado_estoque, lado_compra) if lado is not None)
    base, pendencias_da_unidade = _base_comum(lados)
    pendencias += tuple(p for lado in lados for p in lado.pendencias) + pendencias_do_preco + pendencias_da_unidade
    return ItemDespensa(
        ingrediente=nome,
        na_planilha=_como_escrito(estoque[0]) if estoque else None,
        unidade_base=base,
        quantidade=_na_base(lado_estoque, base),
        quantidade_comprada=_na_base(lado_compra, base),
        preco_pago=preco,
        pendencias=pendencias,
    )


def montar_despensa(planilha: Planilha) -> Despensa:
    """Cruza as duas abas pelo nome do ingrediente (CA-02) e registra as inconsistências (CA-03)."""
    nomes: dict[str, str] = {}
    estoque: dict[str, tuple[Linha, ...]] = {}
    compra: dict[str, tuple[Linha, ...]] = {}
    for grupo, linhas in ((estoque, planilha.despensa), (compra, planilha.precos)):
        for linha in linhas:
            chave = _chave(linha.ingrediente)
            nomes.setdefault(chave, linha.ingrediente)
            grupo[chave] = (*grupo.get(chave, ()), linha)
    itens = tuple(_montar_item(nome, estoque.get(chave, ()), compra.get(chave, ())) for chave, nome in nomes.items())
    return Despensa(origem=str(planilha.caminho), itens=itens)


def informar_embalagem(despensa: Despensa, ingrediente: str, tamanho: str | None = None, usa_por_unidade: bool = False) -> Despensa:
    """Resolve um item em `un` sem gramatura com a resposta dela (CA-02c)."""
    item = despensa.item(ingrediente)
    if bool(tamanho) == usa_por_unidade:
        raise EntradaInvalida("Informe só uma das duas respostas dela: o tamanho da embalagem ou que ela usa por unidade.")
    if item.unidade_base is None:
        raise EntradaInvalida(f"{item.ingrediente} tem outra inconsistência antes desta. Resolva com {TOOL_CORRECAO}.")
    if item.unidade_base != "un":
        raise EntradaInvalida(
            f"{item.ingrediente} já está em {item.unidade_base}. Para mudar os valores, use {TOOL_CORRECAO}."
        )
    restantes = tuple(p for p in item.pendencias if p.tipo is not TipoPendencia.SEM_GRAMATURA)
    if usa_por_unidade:
        return despensa.com_item(item.model_copy(update={
            "pendencias": restantes, "confirmacao": "ela confirmou que usa por unidade",
        }))
    embalagem = interpretar_tamanho(tamanho)
    return despensa.com_item(item.model_copy(update={
        "unidade_base": embalagem.base,
        "quantidade": _vezes(item.quantidade, embalagem.fator),
        "quantidade_comprada": _vezes(item.quantidade_comprada, embalagem.fator),
        "pendencias": restantes,
        "confirmacao": f"ela informou que cada embalagem tem {formatar_numero(embalagem.fator)} {embalagem.base}",
    }))


def _vezes(valor: Decimal | None, fator: Decimal) -> Decimal | None:
    return None if valor is None else sem_zeros_a_direita(valor * fator)


def corrigir_item(
    despensa: Despensa, ingrediente: str, quantidade_em_estoque: str, quantidade_comprada: str, unidade: str, preco_pago: str,
) -> Despensa:
    """Troca os valores de um item pelos que ela informou (CA-03). Valor inválido não grava nada."""
    atual = despensa.item(ingrediente)
    estoque = Linha(ONDE_ELA_INFORMOU, atual.ingrediente, quantidade_em_estoque, unidade)
    compra = Linha(ONDE_ELA_INFORMOU, atual.ingrediente, quantidade_comprada, unidade, preco_pago)
    novo = _montar_item(atual.ingrediente, (estoque,), (compra,))
    problemas = [p.descricao for p in novo.pendencias if p.tipo is not TipoPendencia.SEM_GRAMATURA]
    if problemas:
        raise EntradaInvalida(f"Não registrei {atual.ingrediente}: " + "; ".join(dict.fromkeys(problemas)) + ".")
    return despensa.com_item(novo.model_copy(update={
        "na_planilha": atual.na_planilha, "confirmacao": "valores informados por ela",
    }))


def _medida(valor: Decimal | None, base: Base | None) -> str | None:
    return None if valor is None or base is None else f"{formatar_numero(valor)} {base}"


def descrever_pendencias(item: ItemDespensa) -> list[dict[str, str]]:
    return [
        {
            "ingrediente": item.ingrediente,
            "tipo": p.tipo.value,
            "descricao": p.descricao,
            "como_resolver": COMO_RESOLVER_GRAMATURA if p.tipo is TipoPendencia.SEM_GRAMATURA else COMO_RESOLVER_VALORES,
        }
        for p in item.pendencias
    ]


def descrever_item(item: ItemDespensa) -> dict[str, Any]:
    """O item como a tool mostra: valores prontos para exibir e as parcelas da conta (RNF-01c)."""
    custo = item.custo_unitario()
    preco = None if item.preco_pago is None else formatar_reais(item.preco_pago)
    comprada = _medida(item.quantidade_comprada, item.unidade_base)
    custo_exibido = None if custo is None else f"{formatar_reais(custo)} por {item.unidade_base}"
    return {
        "ingrediente": item.ingrediente,
        "na_planilha": item.na_planilha,
        "em_estoque": _medida(item.quantidade, item.unidade_base),
        "preco_pago": preco,
        "quantidade_comprada": comprada,
        "custo_unitario": custo_exibido,
        "conta": None if custo is None else f"{preco} ÷ {comprada} = {custo_exibido}",
        "confirmacao": item.confirmacao,
        "pendencias": [{k: v for k, v in p.items() if k != "ingrediente"} for p in descrever_pendencias(item)],
    }
