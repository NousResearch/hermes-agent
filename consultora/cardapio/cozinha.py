"""Estado da cozinha: o que ela respondeu, em quatro grupos e três valores (CA-07, CA-10c).

Funções puras: recebem a cozinha atual e devolvem uma cozinha nova. Um item que
não está registrado ainda não foi respondido, e isso nunca vale como "tem"
(RNF-05a). O nome do item é texto livre, comparado sem diferença de maiúscula,
espaço ou acento, para que "Panela de Pressao" e "panela de pressão" sejam o
mesmo item.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cardapio.erros import EntradaInvalida

_CONFIG = ConfigDict(frozen=True, extra="forbid")

Grupo = Literal["utensilios", "tecnicas", "gas_energia", "geladeira_tempo"]
# Grupo -> como dizer o grupo a ela (CA-07).
GRUPOS: dict[Grupo, str] = {
    "utensilios": "utensílios e equipamentos",
    "tecnicas": "técnicas e habilidades",
    "gas_energia": "gás e energia",
    "geladeira_tempo": "geladeira e tempo",
}

CAMPOS_DA_RESPOSTA = ("grupo", "item", "resposta")
TAMANHO_MAXIMO_DO_ITEM = 80


class Resposta(str, Enum):
    TEM = "tem"
    NAO_TEM = "nao_tem"
    NAO_RESPONDIDO = "nao_respondido"


def chave_do_item(nome: str) -> str:
    """O nome como é comparado: sem maiúscula, sem espaço sobrando e sem acento."""
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", nome) if not unicodedata.combining(c))
    return " ".join(sem_acento.split()).casefold()


def _nome_guardado(nome: str) -> str:
    return " ".join(nome.split()).lower()


class Cozinha(BaseModel):
    """O que ela já respondeu sobre a cozinha, nos quatro grupos do CA-07."""

    model_config = _CONFIG

    utensilios: dict[str, Resposta] = Field(default_factory=dict)
    tecnicas: dict[str, Resposta] = Field(default_factory=dict)
    gas_energia: dict[str, Resposta] = Field(default_factory=dict)
    geladeira_tempo: dict[str, Resposta] = Field(default_factory=dict)

    def nome_registrado(self, grupo: Grupo, item: str) -> str | None:
        procurado = chave_do_item(item)
        return next((nome for nome in getattr(self, grupo) if chave_do_item(nome) == procurado), None)

    def resposta(self, grupo: Grupo, item: str) -> Resposta:
        registrado = self.nome_registrado(grupo, item)
        return Resposta.NAO_RESPONDIDO if registrado is None else getattr(self, grupo)[registrado]

    def grupo_de(self, item: str) -> Grupo | None:
        """Em que grupo o item já está registrado, se estiver."""
        return next((grupo for grupo in GRUPOS if self.nome_registrado(grupo, item) is not None), None)

    def com_resposta(self, grupo: Grupo, item: str, resposta: Resposta) -> Cozinha:
        """Grava ou corrige uma resposta. `NAO_RESPONDIDO` retira o item: ausência é a única forma de não respondido."""
        nome = self.nome_registrado(grupo, item) or _nome_guardado(item)
        if resposta is Resposta.NAO_RESPONDIDO:
            respostas = {n: r for n, r in getattr(self, grupo).items() if n != nome}
        else:
            respostas = {**getattr(self, grupo), nome: resposta}
        return self.model_copy(update={grupo: respostas})


@dataclass(frozen=True)
class Registro:
    """Uma resposta gravada, com o que havia antes: é o que deixa o agente dizer a ela o que mudou."""

    grupo: Grupo
    item: str
    resposta: Resposta
    anterior: Resposta


def _interpretar(entrada: object, posicao: int) -> tuple[Grupo, str, Resposta]:
    onde = f"na resposta {posicao}"
    if not isinstance(entrada, Mapping):
        raise EntradaInvalida(f"Cada resposta precisa de grupo, item e resposta; {onde} veio '{entrada}'.")
    sobrando = [campo for campo in entrada if campo not in CAMPOS_DA_RESPOSTA]
    if sobrando:
        raise EntradaInvalida(f"Não conheço o campo '{sobrando[0]}' ({onde}). Use só {', '.join(CAMPOS_DA_RESPOSTA)}.")
    grupo, item, resposta = (entrada.get(campo) for campo in CAMPOS_DA_RESPOSTA)
    if grupo not in GRUPOS:
        opcoes = "; ".join(f"{g} ({nome})" for g, nome in GRUPOS.items())
        raise EntradaInvalida(f"Não conheço o grupo '{grupo}' ({onde}). Os grupos são: {opcoes}.")
    if not isinstance(item, str) or not item.strip():
        raise EntradaInvalida(f"Falta o nome do item ({onde}): diga o equipamento, a técnica ou a condição da cozinha.")
    if len(_nome_guardado(item)) > TAMANHO_MAXIMO_DO_ITEM:
        raise EntradaInvalida(
            f"O nome do item precisa ser curto, até {TAMANHO_MAXIMO_DO_ITEM} letras ({onde}): "
            "só o equipamento, a técnica ou a condição, não a frase dela."
        )
    valores = [r.value for r in Resposta]
    if not isinstance(resposta, str) or resposta not in valores:
        raise EntradaInvalida(f"Não entendi a resposta '{resposta}' para {item.strip()} ({onde}). Use: {', '.join(valores)}.")
    return grupo, item, Resposta(resposta)


def registrar_respostas(cozinha: Cozinha, respostas: object) -> tuple[Cozinha, tuple[Registro, ...]]:
    """Grava as respostas dela de uma vez (CA-07). Uma entrada inválida recusa todas (RNF-01d)."""
    if not isinstance(respostas, (list, tuple)):
        raise EntradaInvalida("As respostas precisam vir em uma lista, uma entrada por item da cozinha.")
    if not respostas:
        raise EntradaInvalida("Não veio nenhuma resposta para registrar.")
    registros: tuple[Registro, ...] = ()
    vistos: set[str] = set()
    for posicao, entrada in enumerate(respostas, start=1):
        grupo, item, resposta = _interpretar(entrada, posicao)
        if chave_do_item(item) in vistos:
            raise EntradaInvalida(f"'{item.strip()}' aparece mais de uma vez na mesma chamada. Mande cada item uma vez só.")
        vistos.add(chave_do_item(item))
        registrado_em = cozinha.grupo_de(item)
        if registrado_em not in (None, grupo):
            raise EntradaInvalida(
                f"'{item.strip()}' já está registrado no grupo {registrado_em} ({GRUPOS[registrado_em]}). "
                "Use esse grupo para corrigir a resposta."
            )
        anterior = cozinha.resposta(grupo, item)
        nome = cozinha.nome_registrado(grupo, item) or _nome_guardado(item)
        cozinha = cozinha.com_resposta(grupo, item, resposta)
        registros += (Registro(grupo, nome, resposta, anterior),)
    return cozinha, registros


def descrever_registro(registro: Registro) -> dict[str, str]:
    return {
        "grupo": registro.grupo,
        "item": registro.item,
        "resposta": registro.resposta.value,
        "resposta_anterior": registro.anterior.value,
    }


def descrever_cozinha(cozinha: Cozinha) -> list[dict[str, Any]]:
    """A cozinha como a tool mostra: por grupo, o que ela tem ou domina e o que não (CA-10c)."""
    return [
        {
            "grupo": grupo,
            "nome": nome,
            "tem": [item for item, r in getattr(cozinha, grupo).items() if r is Resposta.TEM],
            "nao_tem": [item for item, r in getattr(cozinha, grupo).items() if r is Resposta.NAO_TEM],
        }
        for grupo, nome in GRUPOS.items()
    ]
