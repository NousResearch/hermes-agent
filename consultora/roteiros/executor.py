"""Conduz um cenário turno a turno pela CLI do Hermes e confere o resultado (ADR 0008).

Cada execução roda em um perfil do Hermes só dela, em `hermes_home/profiles/`,
com um arquivo de estado próprio. O perfil compartilha o ambiente instalado do
`hermes_home/` (um `HERMES_HOME` avulso exigiria outra instalação inteira).
Os eventos ficam em `consultora/var/roteiros/<execução>/`. Usa rede e modelo:
não faz parte dos testes do RNF-09.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import hermes_local
from roteiros.cenario import Cenario, Execucao
from roteiros.eventos import Turno, ler_eventos

PASTA_DAS_EXECUCOES = hermes_local.CONSULTORA_DIR / "var" / "roteiros"
# O que define a consultora dentro do hermes_home versionado (ADR 0007).
ARQUIVOS_DO_HERMES_HOME = (hermes_local.CONFIG_MODELO, "SOUL.md", ".no-bundled-skills")
PASTAS_DO_HERMES_HOME = ("skills/cardapio",)
ARQUIVO_DE_SEGREDOS = ".env"
PASTA_DE_PERFIS = "profiles"
PREFIXO_DO_PERFIL = "roteiro"
PASTA_DE_LOGS = "logs"
LIMITE_POR_TURNO_S = 300
ARGUMENTOS_DO_TURNO = ("chat", "--query-file", "-", "--format", "stream-json")
ARGUMENTOS_PARA_ENCERRAR = ("gateway", "stop")
LIMITE_PARA_ENCERRAR_S = 60


def preparar_execucao(cenario: str, origem: Path, agora: datetime) -> tuple[Path, Path]:
    """Cria o perfil da execução e a pasta de evidências. Devolve (perfil, pasta)."""
    nome = f"{PREFIXO_DO_PERFIL}-{cenario}-{agora.strftime('%Y%m%d-%H%M%S-%f')}"
    perfil = origem / PASTA_DE_PERFIS / nome
    pasta = PASTA_DAS_EXECUCOES / nome
    perfil.mkdir(parents=True)
    pasta.mkdir(parents=True)
    for arquivo in ARQUIVOS_DO_HERMES_HOME:
        shutil.copyfile(origem / arquivo, perfil / arquivo)
    for subpasta in PASTAS_DO_HERMES_HOME:
        if (origem / subpasta).exists():
            shutil.copytree(origem / subpasta, perfil / subpasta)
    hermes_local.preparar_config(perfil)
    _gravar_env_do_perfil(origem / ARQUIVO_DE_SEGREDOS, perfil / ARQUIVO_DE_SEGREDOS, pasta / "estado.json")
    return perfil, pasta


def _gravar_env_do_perfil(segredos: Path, destino: Path, estado: Path) -> None:
    """Copia as chaves e fixa os caminhos desta execução.

    O gateway do Hermes atende todos os perfis e resolve `${VAR}` pelo `.env`
    de cada um (ADR 0002). É o `.env` do perfil que isola uma execução da outra.
    """
    caminhos = {
        "CONSULTORA_DIR": hermes_local.CONSULTORA_DIR,
        "CONSULTORA_PYTHON": hermes_local.python_da_consultora(),
        "ESTADO_PATH": estado,
        "DESPENSA_XLSX": hermes_local.DESPENSA_PADRAO,
    }
    linhas = segredos.read_text(encoding="utf-8").splitlines() if segredos.exists() else []
    linhas = [linha for linha in linhas if linha.split("=", 1)[0].strip() not in caminhos]
    linhas += [f"{nome}={valor.as_posix()}" for nome, valor in caminhos.items()]
    destino.write_text("\n".join(linhas) + "\n", encoding="utf-8")


def rodar_turno(fala: str, sessao: str | None, ambiente: dict[str, str]) -> tuple[Turno, str]:
    argumentos = [*ARGUMENTOS_DO_TURNO, *(["--resume", sessao] if sessao else [])]
    processo = subprocess.run(
        hermes_local.comando_hermes(ambiente, argumentos),
        input=fala, cwd=hermes_local.RAIZ, env=ambiente,
        capture_output=True, text=True, encoding="utf-8", timeout=LIMITE_POR_TURNO_S, check=False,
    )
    return Turno(fala, ler_eventos(processo.stdout), processo.returncode), processo.stderr


def executar(cenario: Cenario, base: dict[str, str], agora: datetime | None = None) -> Execucao:
    perfil, pasta = preparar_execucao(cenario.nome, hermes_local.HERMES_HOME_PADRAO, agora or datetime.now())
    estado = pasta / "estado.json"
    ambiente = hermes_local.ambiente_da_consultora(base, hermes_home=perfil)
    turnos: tuple[Turno, ...] = ()
    try:
        # Um gateway que subiu só com o perfil principal recusa o perfil novo
        # (`profile_parked`) até a próxima varredura. Parado, sobe no primeiro
        # turno já com os dois perfis.
        _parar_gateway(hermes_local.ambiente_da_consultora(base))
        while len(turnos) < cenario.limite_de_turnos:
            fala = cenario.proxima_fala(turnos)
            if fala is None:
                break
            continua = bool(turnos) and len(turnos) not in cenario.sessao_nova
            sessao = turnos[-1].session_id if continua else None
            turno, diagnostico = rodar_turno(fala, sessao, ambiente)
            _registrar(pasta, len(turnos) + 1, turno, diagnostico)
            turnos = (*turnos, turno)
            if turno.codigo_de_saida != 0:
                break
    finally:
        _encerrar(base, perfil, pasta)
    return Execucao(cenario.nome, turnos, cenario.conferir(turnos, estado), pasta)


def _registrar(pasta: Path, numero: int, turno: Turno, diagnostico: str) -> None:
    with (pasta / "eventos.jsonl").open("a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps({"type": "fala", "turno": numero, "text": turno.fala}, ensure_ascii=False) + "\n")
        for evento in turno.eventos:
            arquivo.write(json.dumps({**evento.dados, "turno": numero}, ensure_ascii=False) + "\n")
    (pasta / f"turno-{numero:02d}.stderr.txt").write_text(diagnostico, encoding="utf-8")


def _parar_gateway(ambiente: dict[str, str]) -> None:
    subprocess.run(
        hermes_local.comando_hermes(ambiente, list(ARGUMENTOS_PARA_ENCERRAR)),
        cwd=hermes_local.RAIZ, env=ambiente, capture_output=True,
        timeout=LIMITE_PARA_ENCERRAR_S, check=False,
    )


def _encerrar(base: dict[str, str], perfil: Path, pasta: Path) -> None:
    """Para o gateway, guarda os logs do perfil junto das evidências e apaga o perfil.

    O gateway é um só para o `hermes_home/` inteiro e continua de pé entre
    chamadas; parar a partir do perfil só estaciona o perfil.
    """
    principal = hermes_local.ambiente_da_consultora(base)
    for ambiente in (hermes_local.ambiente_da_consultora(base, hermes_home=perfil), principal):
        _parar_gateway(ambiente)
    if (perfil / PASTA_DE_LOGS).exists():
        shutil.copytree(perfil / PASTA_DE_LOGS, pasta / PASTA_DE_LOGS, dirs_exist_ok=True)
    shutil.rmtree(perfil, ignore_errors=True)
