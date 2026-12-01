"""Aplica no runtime (dentro do container do gateway) os ajustes da revisão de 01/12/2026.

Executado por scripts/tars_aplicar_revisao.ps1, como usuário hermes:

    docker exec -u hermes -i tars-gateway /opt/hermes/.venv/bin/python - <stage> [--dry-run] < scripts/tars_revisao_runtime.py

<stage> é a pasta (dentro do container) onde o .ps1 copiou os arquivos do repositório.
Idempotente: cada passo verifica o estado antes de mudar e guarda o original em
$HERMES_HOME/backups/revisao-<data>/ antes da primeira alteração. Nada é apagado:
a skill aposentada é movida para o backup.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("HERMES_HOME", "/opt/data"))
STAGE = Path(sys.argv[1])
DRY = "--dry-run" in sys.argv[2:]
BACKUP = HOME / "backups" / f"revisao-{time.strftime('%Y%m%d-%H%M%S')}"
MARCADOR_SOUL = "## Dados públicos do Brasil"

NOVA_SECAO_SOUL = """## Dados públicos do Brasil
- Para qualquer dado público brasileiro (IBGE, Câmara, Senado, TSE, Pix, SUS, Transparência, contratos, segurança, clima), carregue a skill `mcp-brasil` antes da primeira consulta e siga o procedimento dela.
- Fluxo mínimo, mesmo sem a skill: `tool_search` em português → `tool_describe` → `tool_call` com o nome exato devolvido e só os argumentos do schema. Nunca alegue resultado sem retorno da ferramenta.
- Responda com período e fonte (órgão; link só se veio literal da ferramenta). Falha de consulta não é zero: diga a limitação em uma frase.
- Não reidentifique pessoas nem contorne mascaramento; dados agregados não identificam transações ou indivíduos. Sem aconselhamento jurídico, médico ou financeiro definitivo.

## Memória
- Ao chamar `memory`, passe sempre `target='user'` (perfil do operador) ou `target='memory'` (notas do ambiente). Se o arquivo estiver cheio, encurte ou remova uma entrada velha na mesma chamada.
"""

log: list[str] = []


def say(msg: str) -> None:
    log.append(msg)
    print(msg, flush=True)


def backup(path: Path) -> None:
    if not path.exists():
        return
    target = BACKUP / path.relative_to(HOME)
    if target.exists():
        return
    if DRY:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        shutil.copytree(path, target)
    else:
        shutil.copy2(path, target)


def write(path: Path, text: str) -> None:
    backup(path)
    if DRY:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-revisao")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# --- config.yaml: aliases de busca e keepalive do MCP Brasil ----------------------------

def _bloco_aliases(aliases: dict, indent: str) -> str:
    linhas = [f"{indent}search_aliases:"]
    for prefixo, palavras in aliases.items():
        linhas.append(f'{indent}  {prefixo}: {json.dumps(palavras, ensure_ascii=False)}')
    return "\n".join(linhas) + "\n"


def ajustar_config() -> None:
    """Edição textual só do bloco mcp_servers.mcp-brasil: um dump YAML reformataria o arquivo todo."""
    from ruamel.yaml import YAML

    cfg_path = HOME / "config.yaml"
    texto = cfg_path.read_text(encoding="utf-8")
    novo = YAML(typ="safe").load((STAGE / "search-aliases.yaml").read_text(encoding="utf-8"))
    aliases = novo["mcp_servers"]["mcp-brasil"]["search_aliases"]
    atual = (YAML(typ="safe").load(texto).get("mcp_servers") or {}).get("mcp-brasil")
    if atual is None:
        say("config: mcp_servers.mcp-brasil não existe; aliases não aplicados.")
        return
    servidor = re.search(r"^(  )mcp-brasil:\n((?:\1  .*\n|\s*\n)*)", texto, re.MULTILINE)
    if servidor is None:
        say("config: bloco mcp-brasil não reconhecido; aliases não aplicados.")
        return
    corpo = servidor.group(2)
    mudou = []
    if dict(atual.get("search_aliases") or {}) != aliases:
        bloco = re.search(r"^(    )search_aliases:\n(?:\1  .*\n)*", corpo, re.MULTILINE)
        novo_bloco = _bloco_aliases(aliases, "    ")
        corpo = corpo[:bloco.start()] + novo_bloco + corpo[bloco.end():] if bloco else corpo + novo_bloco
        mudou.append(f"search_aliases ({len(atual.get('search_aliases') or {})} → {len(aliases)} prefixos)")
    if atual.get("keepalive_interval") != 60:
        corpo, n = re.subn(r"^(    keepalive_interval:).*$", r"\1 60", corpo, flags=re.MULTILINE)
        if not n:
            corpo = "    keepalive_interval: 60\n" + corpo
        mudou.append("keepalive_interval 60")
    if not mudou:
        say("config: MCP Brasil já ajustado.")
        return
    texto_novo = texto[:servidor.start(2)] + corpo + texto[servidor.end(2):]
    conferido = YAML(typ="safe").load(texto_novo)["mcp_servers"]["mcp-brasil"]
    if conferido.get("search_aliases") != aliases or conferido.get("keepalive_interval") != 60:
        say("config: a edição não conferiu; config.yaml mantido.")
        return
    write(cfg_path, texto_novo)
    say("config: " + ", ".join(mudou))


# --- SOUL.md: regras do MCP Brasil viram skill ------------------------------------------

def ajustar_soul() -> None:
    path = HOME / "SOUL.md"
    if not path.exists():
        say("SOUL.md: não existe; nada a fazer.")
        return
    texto = path.read_text(encoding="utf-8")
    if MARCADOR_SOUL in texto:
        say("SOUL.md: já ajustado.")
        return
    inicio = texto.find("## Uso do MCP Brasil")
    if inicio < 0:
        texto_novo = texto.rstrip() + "\n\n" + NOVA_SECAO_SOUL
        say("SOUL.md: seção do MCP Brasil não encontrada; acrescentei a seção curta no fim.")
    else:
        proxima = re.search(r"^## (?!Uso do MCP Brasil)", texto[inicio + 5:], re.MULTILINE)
        fim = inicio + 5 + proxima.start() if proxima else len(texto)
        antes, depois = texto[:inicio].rstrip(), texto[fim:].lstrip()
        texto_novo = antes + "\n\n" + NOVA_SECAO_SOUL + ("\n" + depois if depois else "")
        say(f"SOUL.md: {len(texto)} → {len(texto_novo)} caracteres (regras do MCP Brasil movidas para a skill mcp-brasil).")
    write(path, texto_novo)


# --- USER.md: entradas velhas e repetidas -------------------------------------------------

USER_TROCAS = (
    ("""## Confirmed Telegram identity
- Telegram sender ID: `1050902221`.
- This ID was verified in the stored Telegram session metadata and is routed to the Hermes `default` profile.
- Keep this sender ID distinct from the Telegram bot's own ID.""",
     """## Confirmed Telegram identity
- Operator's Telegram sender ID: `1050902221` (verified; routed to the `default` profile; not the bot's own ID)."""),
    ("- Uses OpenRouter for model access; currently prefers free inference where available.",
     "- Runs Hermes on a local Ollama model (no cloud fallback by default)."),
)


def ajustar_user() -> None:
    path = HOME / "memories" / "USER.md"
    if not path.exists():
        say("USER.md: não existe.")
        return
    texto = path.read_text(encoding="utf-8")
    novo = texto
    for velho, troca in USER_TROCAS:
        novo = novo.replace(velho, troca)
    if novo == texto:
        say(f"USER.md: nada a trocar ({len(texto)} caracteres).")
        return
    write(path, novo)
    say(f"USER.md: {len(texto)} → {len(novo)} caracteres.")


# --- skills --------------------------------------------------------------------------------

SKILLS = {
    "tars/mcp-brasil": "skills/tars/mcp-brasil",
    "tars/tars-missao": "skills/tars/tars-missao",
    "tars/tars-relatorio": "skills/tars/tars-relatorio",
    "productivity/scheduled-autonomy": "skills/productivity/scheduled-autonomy",
    "research/grounded-citations": "skills/research/grounded-citations",
}


def instalar_skills() -> None:
    pares = dict(SKILLS)
    for modo in sorted((STAGE / "custom-modes").iterdir()):
        pares[f"custom-modes/{modo.name}"] = f"custom-modes/{modo.name}"
    for destino_rel, origem_rel in pares.items():
        origem = STAGE / origem_rel / "SKILL.md"
        destino = HOME / "skills" / destino_rel / "SKILL.md"
        if not origem.exists():
            say(f"skills: {origem_rel} não foi copiada para o stage; pulei.")
            continue
        novo = origem.read_text(encoding="utf-8")
        if destino.exists() and destino.read_text(encoding="utf-8") == novo:
            continue
        acao = "atualizada" if destino.exists() else "instalada"
        write(destino, novo)
        say(f"skills: {destino_rel} {acao}.")

    velha = HOME / "skills" / "public-data-retrieval-workflow"
    if velha.exists():
        if not DRY:
            BACKUP.mkdir(parents=True, exist_ok=True)
            shutil.move(str(velha), str(BACKUP / "skills-aposentadas-public-data-retrieval-workflow"))
        say("skills: public-data-retrieval-workflow aposentada (movida para o backup; substituída por mcp-brasil).")


# --- cron: boletins ------------------------------------------------------------------------

def ajustar_cron() -> None:
    path = HOME / "cron" / "jobs.json"
    if not path.exists():
        say("cron: jobs.json não existe.")
        return
    backup(path)
    jobs = json.loads(path.read_text(encoding="utf-8")).get("jobs", [])
    instalados = {p.parent.name for p in (HOME / "skills").rglob("SKILL.md")}
    for job in jobs:
        nome = job.get("name", "")
        if not nome.startswith("Boletim"):
            continue
        args = []
        atuais = set(job.get("skills") or [])
        desejadas = ["scheduled-autonomy"]
        if re.search(r"Economia|Política", nome):
            desejadas.append("grounded-citations")
        for skill in desejadas:
            if skill not in atuais and (skill in instalados or DRY):
                args += ["--add-skill", skill]
        if int(job.get("grace_minutes") or 0) < 45:
            args += ["--grace-minutes", "45"]
        prompt = job.get("prompt") or ""
        novo_prompt = re.sub(r"\bno SearXNG\b", "na web", prompt)
        if novo_prompt != prompt:
            args += ["--prompt", novo_prompt]
        if not args:
            say(f"cron: '{nome}' já ajustado.")
            continue
        resumo = " ".join(a for a in args if a.startswith("--"))
        if DRY:
            say(f"cron: '{nome}' receberia {resumo}.")
            continue
        r = subprocess.run(["hermes", "cron", "edit", job["id"], *args], check=False, capture_output=True, text=True)
        if r.returncode == 0:
            say(f"cron: '{nome}' {resumo}.")
        else:
            say(f"cron: falha ao editar '{nome}': {(r.stderr or r.stdout).strip()[:300]}")


def main() -> None:
    if not STAGE.is_dir():
        sys.exit(f"stage {STAGE} não existe")
    say(("[simulação] " if DRY else "") + f"backup em {BACKUP}")
    ajustar_config()
    ajustar_soul()
    ajustar_user()
    instalar_skills()
    ajustar_cron()
    if not DRY and BACKUP.exists():
        (BACKUP / "LEIAME.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
