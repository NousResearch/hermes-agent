"""Chama o Hermes deste repositório já configurado como a consultora.

Uso: python consultora/hermes_local.py [argumentos do hermes]

Faz o que o `activate` do Hermes faz (compõe o ambiente pelo `pm`), com quatro
diferenças que a consultora precisa (ADRs 0002, 0007, 0009 e 0010):
- `HERMES_HOME` aponta para `hermes_home/` deste repositório;
- as ferramentas baixadas ficam fora do repositório (`HERMES_RUNTIME_DIR`);
- o `config.yaml` em uso é refeito a partir do modelo versionado;
- a conversa só abre se o servidor MCP `cardapio` responder.

O `hermes` roda da raiz do repositório, onde está o `.hermes.md` da consultora.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CONSULTORA_DIR = RAIZ / "consultora"
HERMES_HOME_PADRAO = RAIZ / "hermes_home"
ESTADO_PADRAO = CONSULTORA_DIR / "var" / "estado.json"
DESPENSA_PADRAO = RAIZ / "docs" / "despensa_dona_maria.xlsx"
NOME_DA_PASTA_DE_RUNTIME = "consultora-cardapio"
CONFIG_MODELO = "config.modelo.yaml"
CONFIG_EM_USO = "config.yaml"
E_WINDOWS = os.name == "nt"
SERVIDOR_MCP = "cardapio"
ARGUMENTOS_DA_CHECAGEM = ("mcp", "test", SERVIDOR_MCP)
COMANDO_DE_CONVERSA = "chat"
LIMITE_DA_CHECAGEM_S = 60
LINHAS_DO_MOTIVO = 6
CORES_DO_TERMINAL = re.compile(r"\x1b\[[0-9;]*m")


class AmbienteIncompleto(RuntimeError):
    pass


def runtime_dir(ambiente: dict[str, str]) -> Path:
    definido = ambiente.get("HERMES_RUNTIME_DIR", "").strip()
    if definido:
        return Path(definido)
    if E_WINDOWS:
        base = ambiente.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = ambiente.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / NOME_DA_PASTA_DE_RUNTIME / "runtime"


def python_do_hermes(runtime: Path) -> Path:
    relativo = "python.exe" if E_WINDOWS else "bin/python3"
    candidatos = sorted(p / relativo for p in runtime.glob("python-*") if (p / relativo).exists())
    if not candidatos:
        raise AmbienteIncompleto(
            f"Não há Python do Hermes em {runtime}. Rode o script de setup da consultora primeiro."
        )
    return candidatos[-1]


def python_da_consultora() -> Path:
    relativo = "Scripts/python.exe" if E_WINDOWS else "bin/python"
    caminho = CONSULTORA_DIR / ".venv" / relativo
    if not caminho.exists():
        raise AmbienteIncompleto(
            f"Não há ambiente em {caminho.parent.parent}. Rode o script de setup da consultora primeiro."
        )
    return caminho


def preparar_config(hermes_home: Path) -> None:
    """Refaz o config.yaml a partir do modelo versionado.

    O Hermes reescreve o config.yaml em uso (ADR 0007); o modelo é a fonte.
    """
    modelo = hermes_home / CONFIG_MODELO
    if not modelo.exists():
        raise AmbienteIncompleto(f"Falta o modelo de configuração em {modelo}.")
    shutil.copyfile(modelo, hermes_home / CONFIG_EM_USO)


def ambiente_da_consultora(
    base: dict[str, str],
    hermes_home: Path = HERMES_HOME_PADRAO,
) -> dict[str, str]:
    """Ambiente completo para rodar o `hermes` como a consultora."""
    runtime = runtime_dir(base)
    semente = {
        **base,
        "HERMES_HOME": str(hermes_home),
        "HERMES_RUNTIME_DIR": str(runtime),
        "PYTHONPATH": str(RAIZ),
    }
    semente.pop("PYTHONHOME", None)
    semente.pop("VIRTUAL_ENV", None)
    composto = subprocess.run(
        [str(python_do_hermes(runtime)), "-m", "pm.environments"],
        cwd=RAIZ, env=semente, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if composto.returncode != 0:
        raise AmbienteIncompleto(f"O Hermes não compôs o ambiente: {composto.stderr.strip()[-500:]}")
    ambiente = {str(k): str(v) for k, v in json.loads(composto.stdout).items()}
    # Caminhos que o config.yaml referencia como ${VAR} (ADR 0002). Um valor já
    # definido por quem chama (por exemplo DESPENSA_XLSX) é respeitado.
    ambiente["CONSULTORA_DIR"] = str(CONSULTORA_DIR)
    ambiente["CONSULTORA_PYTHON"] = str(python_da_consultora())
    ambiente["ESTADO_PATH"] = base.get("ESTADO_PATH") or str(ESTADO_PADRAO)
    ambiente["DESPENSA_XLSX"] = base.get("DESPENSA_XLSX") or str(DESPENSA_PADRAO)
    return ambiente


def comando_hermes(ambiente: dict[str, str], argumentos: list[str]) -> list[str]:
    runtime = Path(ambiente["HERMES_RUNTIME_DIR"])
    return [str(python_do_hermes(runtime)), str(RAIZ / "hermes"), *argumentos]


def abre_conversa(argumentos: list[str]) -> bool:
    """Sem subcomando (só opções, ou nada) e com `chat`, o hermes abre a conversa."""
    return not argumentos or argumentos[0].startswith("-") or argumentos[0] == COMANDO_DE_CONVERSA


def checar_servidor(ambiente: dict[str, str]) -> None:
    """Recusa seguir se o servidor MCP não responde.

    Sem ele o Hermes abriria a conversa do mesmo jeito, só que sem as tools de
    conta e de estado: a consultora ficaria sem função (ADR 0002, RNF-08).
    """
    comando = comando_hermes(ambiente, list(ARGUMENTOS_DA_CHECAGEM))
    try:
        teste = subprocess.run(
            comando, cwd=RAIZ, env=ambiente, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=LIMITE_DA_CHECAGEM_S, check=False,
        )
    except subprocess.TimeoutExpired as erro:
        raise AmbienteIncompleto(
            f"O servidor de contas da consultora não respondeu em {LIMITE_DA_CHECAGEM_S} s. A conversa não foi aberta."
        ) from erro
    if teste.returncode != 0:
        saida = CORES_DO_TERMINAL.sub("", f"{teste.stdout}\n{teste.stderr}")
        motivo = "\n".join([linha.strip() for linha in saida.splitlines() if linha.strip()][-LINHAS_DO_MOTIVO:])
        raise AmbienteIncompleto(
            "O servidor de contas da consultora não subiu, e sem ele ela não consegue ler a despensa "
            f"nem fazer conta. A conversa não foi aberta.\n{motivo}"
        )


def main() -> int:
    argumentos = sys.argv[1:]
    try:
        preparar_config(HERMES_HOME_PADRAO)
        ambiente = ambiente_da_consultora(dict(os.environ))
        if abre_conversa(argumentos):
            checar_servidor(ambiente)
    except AmbienteIncompleto as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 1
    return subprocess.run(comando_hermes(ambiente, argumentos), cwd=RAIZ, env=ambiente, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
