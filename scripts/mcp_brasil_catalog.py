"""Gera docs/mcp-brasil/CATALOGO.md a partir do tools/list do servidor real.

Carrega o MCP Brasil upstream com os overrides do Hermes (bootstrap.py) em
memória, lista as ferramentas com um cliente FastMCP e escreve o catálogo em
Markdown na saída padrão. Nada é consultado nas fontes externas.

Uso (dentro da imagem do serviço, com as mesmas variáveis do compose):

    docker compose -f docker-compose.windows.yml run --rm --no-deps \
      -v ./scripts:/app/scripts:ro --entrypoint /app/.venv/bin/python \
      mcp-brasil /app/scripts/mcp_brasil_catalog.py > docs/mcp-brasil/CATALOGO.md

Opções:
    --hermes-dir DIR   pasta dos overrides (padrão: /app/hermes)
    --aliases ARQUIVO  config.yaml do Hermes; acrescenta um relatório de
                       divergência entre `search_aliases` e as features reais.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("MCP_BRASIL_TOOL_SEARCH", "none")

RAIZ = "servidor raiz"


def carregar(hermes_dir: Path):
    sys.path.insert(0, str(hermes_dir))
    spec = importlib.util.spec_from_file_location("hermes_bootstrap", hermes_dir / "bootstrap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install_all()
    from _compat import OVERRIDDEN
    from mcp_brasil.server import registry
    return module.mcp, registry, OVERRIDDEN


def tipo(schema: dict) -> str:
    """Tipo legível de um schema JSON (sem o `object` falso de Optional)."""
    if not schema:
        return "qualquer"
    if "enum" in schema:
        return " | ".join(repr(value) for value in schema["enum"])
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [tipo(item) for item in schema[key] if item.get("type") != "null"]
            return " | ".join(dict.fromkeys(options)) or "null"
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(item for item in kind if item != "null")
    if kind == "array":
        return f"lista de {tipo(schema.get('items') or {})}"
    if kind == "object" and "properties" in schema:
        return "objeto"
    return kind or ("objeto" if "$ref" in schema else "qualquer")


def parametros(tool) -> list[str]:
    schema = tool.inputSchema or {}
    required = set(schema.get("required") or ())
    linhas = []
    for nome, prop in sorted((schema.get("properties") or {}).items()):
        partes = [f"`{nome}` ({tipo(prop)}; {'obrigatório' if nome in required else 'opcional'})"]
        if nome not in required and "default" in prop and prop["default"] is not None:
            partes.append(f"padrão `{prop['default']}`")
        if prop.get("description"):
            partes.append(prop["description"].strip())
        linhas.append(" · ".join(partes))
    return linhas


def feature_de(nome: str, features: list[str]) -> str:
    for prefixo in features:  # já ordenadas do maior para o menor
        if nome.startswith(prefixo + "_"):
            return prefixo
    return RAIZ


def resumo(texto: str, limite: int = 300) -> str:
    texto = " ".join((texto or "").split())
    return texto if len(texto) <= limite else texto[: limite - 1].rsplit(" ", 1)[0] + "…"


def ler_aliases(caminho: Path) -> dict[str, str]:
    import yaml

    config = yaml.safe_load(caminho.read_text(encoding="utf-8")) or {}
    servidor = (config.get("mcp_servers") or {}).get("mcp-brasil") or {}
    return servidor.get("search_aliases") or {}


async def listar(mcp):
    from fastmcp import Client

    async with Client(mcp) as client:
        return await client.list_tools()


def gerar(mcp, registry, overridden, aliases: dict[str, str] | None) -> str:
    tools = asyncio.run(listar(mcp))
    metas = {nome: feature.meta for nome, feature in registry.features.items()}
    prefixos = sorted(metas, key=len, reverse=True)
    grupos: dict[str, list] = {}
    for tool in sorted(tools, key=lambda item: item.name):
        grupos.setdefault(feature_de(tool.name, prefixos), []).append(tool)

    out = [
        "# Catálogo MCP Brasil",
        "",
        f"> Gerado em {date.today().isoformat()} por `scripts/mcp_brasil_catalog.py` a partir do `tools/list` "
        "do serviço com os overrides do Hermes. **Não edite à mão**: rode o script de novo.",
        "",
        f"{len(tools)} ferramentas em {len([g for g in grupos if g != RAIZ])} features. "
        "✱ marca ferramenta substituída por override local (`docker/mcp-brasil/`); "
        "✎ marca ferramenta que altera estado local (ex.: refrescar cache). "
        "O schema vivo (`tool_describe`) continua sendo a autoridade.",
        "",
    ]
    skipped = getattr(registry, "skipped", None) or {}
    if skipped:
        nomes = ", ".join(f"`{nome}`" for nome in sorted(skipped))
        out += [f"Features não carregadas neste ambiente (credencial ausente): {nomes}.", ""]

    for grupo in sorted(grupos, key=lambda nome: (nome == RAIZ, nome)):
        lista = grupos[grupo]
        out.append(f"## `{grupo}` — {len(lista)} ferramenta(s)" if grupo != RAIZ
                   else f"## Ferramentas do servidor raiz — {len(lista)}")
        meta = metas.get(grupo)
        if meta is not None and meta.description:
            out.append("")
            out.append(meta.description.strip())
        out.append("")
        for tool in lista:
            marcas = ""
            if tool.name in overridden:
                marcas += " ✱"
            if tool.annotations is not None and tool.annotations.readOnlyHint is False:
                marcas += " ✎"
            out.append(f"- **`{tool.name}`**{marcas} — {resumo(tool.description)}")
            params = parametros(tool)
            out.extend(f"  - {linha}" for linha in params) if params else out.append("  - sem parâmetros")
        out.append("")

    if aliases is not None:
        out += ["## Divergência com `search_aliases`", ""]
        orfaos = sorted(chave for chave in aliases if not any(
            nome == chave or nome.startswith(chave + "_") or chave.startswith(nome) for nome in metas))
        sem_alias = sorted(nome for nome in metas if not any(
            nome == chave or nome.startswith(chave + "_") or nome.startswith(chave) for chave in aliases))
        out.append("Aliases sem feature correspondente: " + (", ".join(f"`{c}`" for c in orfaos) or "nenhum") + ".")
        out.append("")
        out.append("Features sem alias: " + (", ".join(f"`{n}`" for n in sem_alias) or "nenhuma") + ".")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hermes-dir", type=Path, default=Path(os.environ.get("MCP_BRASIL_HERMES_DIR", "/app/hermes")))
    parser.add_argument("--aliases", type=Path)
    args = parser.parse_args()
    mcp, registry, overridden = carregar(args.hermes_dir)
    aliases = ler_aliases(args.aliases) if args.aliases else None
    sys.stdout.write(gerar(mcp, registry, overridden, aliases))


if __name__ == "__main__":
    main()
