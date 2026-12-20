"""Estado da consultora: schema, leitura e gravação atômica (ADR 0003).

Regras que este módulo garante:
- arquivo ausente ou ilegível significa "não respondido", nunca "atendido" (RNF-05a);
- o arquivo ilegível é preservado com outro nome, não apagado (RNF-08);
- dinheiro trafega como texto decimal, nunca como ponto flutuante (RNF-01b);
- toda alteração produz um estado novo; a gravação é atômica.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cardapio.decimais import Dec
from cardapio.despensa import Despensa

VERSAO_SCHEMA = 1
ORCAMENTO_INICIAL = Decimal("80.00")
SUFIXO_ILEGIVEL = "ilegivel"
FORMATO_DATA_ARQUIVO = "%Y%m%d-%H%M%S"

Grupo = Literal["utensilios", "tecnicas", "gas_energia", "geladeira_tempo"]

_CONFIG = ConfigDict(frozen=True, extra="forbid")


class Resposta(str, Enum):
    TEM = "tem"
    NAO_TEM = "nao_tem"
    NAO_RESPONDIDO = "nao_respondido"


class Cozinha(BaseModel):
    """O que ela já respondeu sobre a cozinha, nos quatro grupos do CA-07."""

    model_config = _CONFIG

    utensilios: dict[str, Resposta] = Field(default_factory=dict)
    tecnicas: dict[str, Resposta] = Field(default_factory=dict)
    gas_energia: dict[str, Resposta] = Field(default_factory=dict)
    geladeira_tempo: dict[str, Resposta] = Field(default_factory=dict)

    def resposta(self, grupo: Grupo, item: str) -> Resposta:
        return getattr(self, grupo).get(item, Resposta.NAO_RESPONDIDO)


class Estado(BaseModel):
    model_config = _CONFIG

    versao_schema: Literal[1] = VERSAO_SCHEMA
    orcamento_inicial: Dec = ORCAMENTO_INICIAL
    cozinha: Cozinha = Field(default_factory=Cozinha)
    # A planilha depois de lida, com o que ela já resolveu. `None`: ainda não foi lida.
    despensa: Despensa | None = None

    def com_despensa(self, despensa: Despensa) -> Estado:
        return self.model_copy(update={"despensa": despensa})

    def com_resposta(self, grupo: Grupo, item: str, resposta: Resposta) -> Estado:
        respostas = {**getattr(self.cozinha, grupo), item: resposta}
        cozinha = self.cozinha.model_copy(update={grupo: respostas})
        return self.model_copy(update={"cozinha": cozinha})


@dataclass(frozen=True)
class Carga:
    """Resultado de ler o estado. `aviso` vem preenchido quando o arquivo estava ilegível."""

    estado: Estado
    aviso: str | None = None


def carregar(caminho: Path, agora: datetime | None = None) -> Carga:
    if not caminho.exists():
        return Carga(Estado())
    try:
        estado = Estado.model_validate(json.loads(caminho.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as erro:
        preservado = _preservar_ilegivel(caminho, agora or datetime.now())
        aviso = (
            "O arquivo de estado não pôde ser lido e foi guardado como "
            f"{preservado.name}. O estado recomeçou vazio: nada sobre a cozinha "
            f"está respondido e nenhum prato está aceito. Motivo: {type(erro).__name__}."
        )
        return Carga(Estado(), aviso)
    return Carga(estado)


def gravar(caminho: Path, estado: Estado) -> None:
    """Grava em arquivo temporário na mesma pasta e troca pelo definitivo."""
    conteudo = estado.model_dump_json(indent=2)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    descritor, temporario = tempfile.mkstemp(dir=caminho.parent, prefix=".estado-", suffix=".tmp")
    try:
        with os.fdopen(descritor, "w", encoding="utf-8") as arquivo:
            arquivo.write(conteudo)
        os.replace(temporario, caminho)
    except BaseException:
        Path(temporario).unlink(missing_ok=True)
        raise


def _preservar_ilegivel(caminho: Path, agora: datetime) -> Path:
    carimbo = agora.strftime(FORMATO_DATA_ARQUIVO)
    destino = caminho.with_name(f"{caminho.stem}.{SUFIXO_ILEGIVEL}-{carimbo}{caminho.suffix}")
    os.replace(caminho, destino)
    return destino
