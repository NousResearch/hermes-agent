"""PF/PRF catalog fallback and Telegram-friendly formatting for MCP Brasil."""

from __future__ import annotations

import asyncio
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

from fastmcp import Context
from mcp_brasil.data import sinesp
from mcp_brasil.data.sinesp import client as sinesp_client
from mcp_brasil.data.dados_gov_br import client as dados_gov_client
from mcp_brasil.exceptions import HttpClientError


PF_URL = "https://www.gov.br/pf/pt-br/acesso-a-informacao/dados-abertos"
PRF_URL = "https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf"
MJSP_CKAN_URL = "https://dados.mj.gov.br/api/3/action"
DATASET_PAGE = "https://dados.gov.br/dados/conjuntos-dados/"
_STOP_WORDS = {
    "dados", "abertos", "de", "da", "do", "e", "em", "por", "para", "policia",
    "federal", "rodoviaria", "rodoviario", "pf", "prf", "dpf", "dprf", "consultar",
    "buscar", "sobre",
}


def _fold(value: str) -> str:
    text = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _urlopen(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "MCP-Brasil-PF-PRF/1.0"})
    with urllib.request.urlopen(request, timeout=35) as response:
        return response.read().decode("utf-8", "replace")


async def _fetch(url: str) -> str:
    return await asyncio.to_thread(_urlopen, url)


class _Anchors(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.items: list[tuple[str, str]] = []
        self.current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "a":
            self.current = [dict(attrs).get("href", ""), ""]

    def handle_data(self, data: str) -> None:
        if self.current is not None:
            self.current[1] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.current is not None:
            href, title = self.current
            self.items.append((title.strip(), urllib.parse.urljoin(PF_URL, href)))
            self.current = None


class _PRFRows(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, str]] = []
        self.row: list[tuple[str, list[str]]] | None = None
        self.cell: list | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = ["", []]
        elif tag == "a" and self.cell is not None:
            href = dict(attrs).get("href", "")
            if href:
                self.cell[1].append(urllib.parse.urljoin(PRF_URL, href))

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell[0] += data

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self.cell is not None and self.row is not None:
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            title = " ".join(re.sub(r"\s+", " ", cell[0]).strip() for cell in self.row if cell[0].strip())
            links = [link for _, hrefs in self.row for link in hrefs]
            if title and links:
                self.rows.append((title, links[0]))
            self.row = None


async def _pf_items() -> list[tuple[str, str]]:
    parser = _Anchors()
    parser.feed(await _fetch(PF_URL))
    seen: set[str] = set()
    items = []
    for title, url in parser.items:
        if "dados.gov.br/dados/conjuntos-dados/" not in url or not title:
            continue
        slug = urllib.parse.urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
        if _fold(title).startswith(("http://", "https://", "www.")) or not title.strip():
            title = slug.replace("---", " — ").replace("--", " — ").replace("-", " ")
        title = {
            "epol — estatisticas de policia judiciaria": "ePol — Estatísticas de Polícia Judiciária",
            "sinarm — sistema nacional de armas": "SINARM — Sistema Nacional de Armas",
        }.get(_fold(title), title)
        if url not in seen:
            seen.add(url)
            items.append((re.sub(r"\s+", " ", title), url))
    return items


async def _prf_items() -> list[tuple[str, str]]:
    parser = _PRFRows()
    parser.feed(await _fetch(PRF_URL))
    seen: set[str] = set()
    items = []
    for title, url in parser.rows:
        clean = re.sub(r"\s+", " ", title).strip()
        if not clean.lower().startswith(("documento csv", "anuário", "anuario")):
            continue
        if url not in seen:
            seen.add(url)
            items.append((clean, url))
    return items


def _agency(query: str) -> set[str]:
    folded = _fold(query)
    tokens = set(re.findall(r"[a-z0-9]+", folded))
    result = set()
    if tokens & {"pf", "dpf", "epol", "sinarm", "sismigra", "siproquim", "gesp"} or "policia federal" in folded:
        result.add("pf")
    if tokens & {"prf", "dprf"} or "policia rodoviaria" in folded or tokens & {"acidente", "acidentes", "multa", "multas", "infracao", "infracoes"}:
        result.add("prf")
    return result


def _topic_tokens(query: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", _fold(query)) if token not in _STOP_WORDS]


def _matches(title: str, query: str) -> bool:
    tokens = _topic_tokens(query)
    if not tokens:
        return True
    haystack = _fold(title)
    synonyms = {"acidente": "acidentes", "multa": "multas", "infracao": "multas", "infracoes": "multas"}
    return all((synonyms.get(token, token) in haystack) for token in tokens)


def _render_catalog(agency: str, items: list[tuple[str, str]], source: str, limit: int) -> str:
    selected = items[:limit]
    if not selected:
        return f"Não encontrei itens correspondentes no catálogo oficial da {agency}.\nFonte: [{agency} — dados abertos]({source})"
    lines = [f"**{agency} — dados abertos ({len(selected)} item(ns))**"]
    for title, url in selected:
        lines.append(f"• [{title}]({url})")
    if len(items) > len(selected):
        lines.append(f"Exibindo {len(selected)} de {len(items)} itens. Use um termo mais específico para filtrar.")
    lines.append(f"Fonte: [{agency} — página oficial]({source})")
    return "\n\n".join(lines)


async def _official_search(query: str, limit: int) -> str | None:
    agencies = _agency(query)
    if not agencies:
        return None
    try:
        outputs = []
        if "pf" in agencies:
            items = await _pf_items()
            items = [(title, url) for title, url in items if _matches(title, query)]
            outputs.append(_render_catalog("Polícia Federal", items, PF_URL, limit))
        if "prf" in agencies:
            items = await _prf_items()
            items = [(title, url) for title, url in items if _matches(title, query)]
            outputs.append(_render_catalog("Polícia Rodoviária Federal", items, PRF_URL, limit))
        return "\n\n".join(outputs)
    except (OSError, urllib.error.URLError, ValueError):
        sources = " · ".join(f"[{name}]({url})" for name, url in (("PF", PF_URL), ("PRF", PRF_URL)) if ("pf" if name == "PF" else "prf") in agencies)
        return f"Não consegui carregar o catálogo oficial neste momento. Consulte diretamente: {sources}"


def _short_id(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F-]{36}", value))


def _format_dataset(detail) -> str:
    title = detail.titulo or detail.nome or "Conjunto sem título"
    lines = [f"**{title}**"]
    if detail.organizacao:
        org = {
            "policia-federal": "Polícia Federal",
            "agencia-nacional-de-transportes-terrestres": "Agência Nacional de Transportes Terrestres (ANTT)",
            "ministerio-da-justica-e-seguranca-publica": "Ministério da Justiça e Segurança Pública",
        }.get(detail.organizacao, detail.organizacao)
        lines.append(f"Organização: {org}")
    if detail.periodicidade:
        lines.append(f"Periodicidade: {detail.periodicidade}")
    if detail.dataUltimaAtualizacaoMetadados:
        lines.append(f"Metadados atualizados: {detail.dataUltimaAtualizacaoMetadados}")
    if detail.dataUltimaAtualizacaoArquivo and _fold(str(detail.dataUltimaAtualizacaoArquivo)) not in {
        "indisponivel", "nao informado", "nao disponivel", "n/a", "none"
    }:
        lines.append(f"Dados atualizados: {detail.dataUltimaAtualizacaoArquivo}")
    else:
        lines.append("Atualização dos dados: não informada no catálogo.")
    if detail.descricao:
        lines.append(re.sub(r"\s+", " ", detail.descricao).strip()[:350])
    for resource in detail.recursos[:8]:
        title = resource.titulo or resource.nomeArquivo or "Recurso"
        meta = " · ".join(value for value in (resource.formato, resource.tipo) if value)
        lines.append(f"• {title}{f' ({meta})' if meta else ''}{f' — [abrir]({resource.link})' if resource.link else ''}")
    lines.append(f"Fonte: [Catálogo Dados.gov.br]({DATASET_PAGE}{detail.id or ''})")
    return "\n\n".join(lines)


def register_pf_prf_tools(mcp) -> None:
    """Use current agency pages when the legacy MJSP CKAN host cannot resolve."""
    provider = next(
        item for item in mcp.providers
        if any(getattr(transform, "_prefix", None) == "sinesp" for transform in item._transforms)
    )
    server = provider._inner.server
    tool_names = (
        "listar_datasets_mjsp", "buscar_datasets_mjsp", "detalhar_dataset_mjsp",
        "listar_organizacoes_mjsp", "listar_datasets_organizacao", "listar_datasets_grupo_seguranca",
    )
    for name in tool_names:
        server.remove_tool(name)

    @server.tool(name="listar_datasets_mjsp")
    async def listar_datasets_mjsp(ctx: Context) -> str:
        """Lista datasets do portal MJSP; inclui as páginas oficiais PF e PRF se o CKAN não responder."""
        await ctx.info("Consultando catálogo MJSP...")
        try:
            names = await sinesp_client.listar_datasets()
            if names:
                return f"**{len(names)} datasets** no portal MJSP. Use `sinesp_buscar_datasets_mjsp` para filtrar."
        except HttpClientError:
            pass
        return (
            "O catálogo CKAN do MJSP está sem resolução DNS neste ambiente; não consigo afirmar a lista completa. "
            f"\n• [Dados abertos da PF]({PF_URL})\n• [Dados abertos da PRF]({PRF_URL})"
        )

    @server.tool(name="buscar_datasets_mjsp")
    async def buscar_datasets_mjsp(texto: str, ctx: Context, limite: int = 10) -> str:
        """Busca datasets PF/PRF nas páginas oficiais atuais; outras consultas dependem do CKAN do MJSP."""
        if not 1 <= limite <= 50:
            return "O limite deve estar entre 1 e 50 itens."
        await ctx.info(f"Buscando datasets: {texto}")
        official = await _official_search(texto, limite)
        if official is not None:
            return official
        try:
            total, datasets = await sinesp_client.buscar_datasets(texto, limite=limite)
        except HttpClientError:
            return (
                "A API CKAN `dados.mj.gov.br` não resolve DNS no container, então essa busca não foi executada. "
                f"Para PF/PRF, use [Dados abertos PF]({PF_URL}) ou [Dados abertos PRF]({PRF_URL})."
            )
        if not datasets:
            return f"Nenhum dataset encontrado para **{texto}** no portal MJSP."
        lines = [f"**{total} dataset(s) encontrados para {texto}**"]
        for item in datasets:
            lines.append(f"• **{item.titulo or item.nome}** · {item.organizacao or 'organização não informada'} · {item.num_recursos} recurso(s)")
            lines.append(f"  Slug: `{item.nome}`")
        return "\n\n".join(lines)

    @server.tool(name="detalhar_dataset_mjsp")
    async def detalhar_dataset_mjsp(dataset_id: str, ctx: Context) -> str:
        """Detalha um conjunto MJSP; aceita ID Dados.gov.br para PF e rótulos PF/PRF."""
        await ctx.info(f"Detalhando dataset: {dataset_id}")
        folded = _fold(dataset_id)
        if folded in {"dpf", "pf", "policia-federal"}:
            return await _official_search("Polícia Federal", 20) or f"Fonte: [PF — dados abertos]({PF_URL})"
        if folded in {"dprf", "prf", "policia-rodoviaria-federal"}:
            return await _official_search("Polícia Rodoviária Federal", 20) or f"Fonte: [PRF — dados abertos]({PRF_URL})"
        detail = None
        if _short_id(dataset_id):
            detail = await dados_gov_client.detalhar_conjunto(dataset_id)
        else:
            results = await dados_gov_client.buscar_conjuntos(pagina=1, nome=dataset_id)
            exact = next(
                (item for item in results.conjuntos if _fold(item.nome or "") == folded or _fold(item.title or "") == folded),
                None,
            )
            if exact and exact.id:
                detail = await dados_gov_client.detalhar_conjunto(exact.id)
        if detail and any(term in _fold(f"{detail.titulo} {detail.nome} {detail.organizacao}") for term in ("policia-federal", "policia rodoviaria", "prf", "dpf", "epol", "sinarm")):
            return _format_dataset(detail)
        try:
            dataset = await sinesp_client.detalhar_dataset(dataset_id)
        except HttpClientError:
            dataset = None
        if dataset:
            return f"**{dataset.titulo or dataset.nome}**\nOrganização: {dataset.organizacao or 'não informada'}\nFonte: [Portal MJSP](https://dados.mj.gov.br/dataset/{dataset.nome})"
        return f"Não encontrei o dataset `{dataset_id}` nos catálogos consultados. Fontes oficiais: [PF]({PF_URL}) · [PRF]({PRF_URL})."

    @server.tool(name="listar_organizacoes_mjsp")
    async def listar_organizacoes_mjsp(ctx: Context) -> str:
        """Lista organizações MJSP; em falha CKAN mostra os pontos oficiais PF/PRF sem inventar contagens."""
        await ctx.info("Listando organizações MJSP...")
        try:
            organizations = await sinesp_client.listar_organizacoes()
            if organizations:
                return "**Organizações MJSP**\n" + "\n".join(f"• {org.nome} — {org.titulo or 'sem título'}" for org in organizations[:40])
        except HttpClientError:
            pass
        return (
            "O CKAN do MJSP não resolve DNS neste ambiente; contagens organizacionais não estão disponíveis. "
            f"\n• Departamento de Polícia Federal (`dpf`) — [página de dados abertos]({PF_URL})"
            f"\n• Polícia Rodoviária Federal (`dprf`) — [página de dados abertos]({PRF_URL})"
        )

    @server.tool(name="listar_datasets_organizacao")
    async def listar_datasets_organizacao(org_id: str, ctx: Context) -> str:
        """Lista datasets de PF/PRF nas páginas oficiais atuais; `org_id` aceita dpf/dprf."""
        await ctx.info(f"Listando dados da organização {org_id}...")
        org = _fold(org_id).replace("_", "-")
        if org in {"dpf", "pf", "policia-federal"}:
            try:
                return _render_catalog("Polícia Federal", await _pf_items(), PF_URL, 30)
            except (OSError, urllib.error.URLError):
                return f"Não foi possível abrir o catálogo oficial da PF. {PF_URL}"
        if org in {"dprf", "prf", "policia-rodoviaria-federal"}:
            try:
                return _render_catalog("Polícia Rodoviária Federal", await _prf_items(), PRF_URL, 30)
            except (OSError, urllib.error.URLError):
                return f"Não foi possível abrir o catálogo oficial da PRF. {PRF_URL}"
        try:
            org_info, datasets = await sinesp_client.detalhar_organizacao(org_id)
        except HttpClientError:
            return f"O CKAN do MJSP não resolve DNS e não consegui listar `{org_id}`. Para PF/PRF, informe `dpf` ou `dprf`."
        if not org_info:
            return f"Organização `{org_id}` não encontrada no portal MJSP."
        lines = [f"**{org_info.titulo or org_info.nome}**"]
        lines.extend(f"• **{item.titulo or item.nome}** · {item.num_recursos} recurso(s) · `{item.nome}`" for item in datasets[:30])
        return "\n".join(lines)

    @server.tool(name="listar_datasets_grupo_seguranca")
    async def listar_datasets_grupo_seguranca(ctx: Context, grupo: str = "seguranca-publica") -> str:
        """Lista datasets do grupo de segurança pública quando a API CKAN do MJSP está disponível."""
        await ctx.info(f"Listando grupo MJSP: {grupo}")
        try:
            title, datasets = await sinesp_client.listar_datasets_grupo(grupo)
        except HttpClientError:
            return f"A API CKAN do MJSP não resolve DNS. Consulte [PF]({PF_URL}) e [PRF]({PRF_URL}) diretamente."
        if title is None:
            return f"Grupo `{grupo}` não encontrado."
        lines = [f"**{title} — {len(datasets)} dataset(s)**"]
        lines.extend(f"• {item.titulo or item.nome} · `{item.nome}`" for item in datasets[:30])
        return "\n".join(lines)


def patch_dados_gov_br(mcp) -> None:
    """Map the live catalog field names and return concise, attributed search results."""
    from mcp_brasil.data.dados_gov_br import tools as dataset_tools

    original_parser = dados_gov_client._parse_conjunto_indice

    def parse_index(item: dict):
        normalized = dict(item)
        normalized.setdefault("organizationName", item.get("nomeOrganizacao"))
        normalized.setdefault("organizationTitle", item.get("tituloOrganizacao"))
        normalized.setdefault("quantidadeRecursos", item.get("qtdRecursos"))
        normalized.setdefault("quantidadeDownloads", item.get("qtdDownloads"))
        normalized.setdefault("dataAtualizacao", item.get("ultimaAlteracaoMetadados"))
        return original_parser(normalized)

    dados_gov_client._parse_conjunto_indice = parse_index
    provider = next(
        item for item in mcp.providers
        if any(getattr(transform, "_prefix", None) == "dados_gov_br" for transform in item._transforms)
    )
    server = provider._inner.server
    server.remove_tool("buscar_conjuntos")

    @server.tool(name="buscar_conjuntos")
    async def buscar_conjuntos(
        ctx: Context,
        pagina: int = 1,
        nome: str | None = None,
        id_organizacao: str | None = None,
    ) -> str:
        """Busca conjuntos de dados e mostra organização real e link oficial, em formato compacto."""
        await ctx.info(f"Buscando conjuntos de dados: {nome or id_organizacao or 'todos'}")
        resultado = await dados_gov_client.buscar_conjuntos(pagina, nome, id_organizacao)
        if not resultado.conjuntos:
            return f"Nenhum conjunto encontrado para {nome or id_organizacao or 'a página informada'}."
        lines = [f"**{len(resultado.conjuntos)} resultado(s) · página {pagina} · total informado: {resultado.total}**"]
        aliases = {
            "agencia-nacional-de-transportes-terrestres": "ANTT",
            "ministerio-da-justica-e-seguranca-publica": "MJSP",
            "policia-federal": "Polícia Federal",
            "policia-rodoviaria-federal": "PRF",
        }
        agencies = _agency(nome or "")
        matches = []
        for item in resultado.conjuntos:
            if agencies:
                searchable = _fold(f"{item.title or ''} {item.nome or ''} {item.organizationName or ''} {item.organizationTitle or ''}")
                if "pf" in agencies and not any(term in searchable for term in ("policia federal", "policia-federal", "dpf", "epol", "sinarm")):
                    continue
                if "prf" in agencies and not any(term in searchable for term in ("policia rodoviaria federal", "policia-rodoviaria-federal", "dprf", "antt")):
                    continue
            matches.append(item)
        if agencies and not matches:
            return f"Nenhum conjunto de PF/PRF correspondente a **{nome}** entre os resultados do catálogo. Consulte as páginas oficiais: [PF]({PF_URL}) · [PRF]({PRF_URL})."
        if agencies:
            lines = [f"**{len(matches)} conjunto(s) relacionado(s) a {', '.join(sorted(agencies)).upper()} · página {pagina}**"]
        for item in matches:
            title = item.title or item.nome or "Conjunto sem título"
            org = aliases.get(item.organizationName or "", item.organizationTitle or item.organizationName or "órgão não informado")
            lines.append(f"• **{title}** · {org}")
            if item.id:
                lines.append(f"  [Metadados e recursos]({DATASET_PAGE}{item.id})")
            if item.dataAtualizacao:
                lines.append(f"  Metadados: {item.dataAtualizacao}")
            if item.quantidadeRecursos:
                lines.append(f"  Recursos: {item.quantidadeRecursos}")
        return "\n\n".join(lines)

    org_server = next(
        item._inner.server for item in mcp.providers
        if any(getattr(transform, "_prefix", None) == "dados_gov_br" for transform in item._transforms)
    )
    org_server.remove_tool("listar_organizacoes")

    @org_server.tool(name="listar_organizacoes")
    async def listar_organizacoes(ctx: Context, pagina: int = 1, nome: str | None = None) -> str:
        """Busca organizações; aplica filtro local aos resultados fuzzy do endpoint do catálogo."""
        await ctx.info(f"Buscando organizações: {nome or 'todas'}")
        if nome and _fold(nome).strip() in {"pf", "dpf", "policia federal", "prf", "dprf", "policia rodoviaria federal"}:
            is_pf = _fold(nome).strip() in {"pf", "dpf", "policia federal"}
            name = "Polícia Federal" if is_pf else "Polícia Rodoviária Federal"
            url = PF_URL if is_pf else PRF_URL
            alias = "dpf" if is_pf else "dprf"
            return f"**{name}** · alias MCP `{alias}`\nO órgão publica dados nesta página oficial; o catálogo público não forneceu uma contagem confiável para essa busca.\nFonte: [{name} — dados abertos]({url})"
        result = await dados_gov_client.listar_organizacoes(pagina=pagina, nome=nome)
        if not nome:
            organizations = result.organizacoes
        else:
            terms = [term for term in re.findall(r"[a-z0-9]+", _fold(nome)) if term not in {"de", "da", "do", "e", "orgao", "organizacao"}]
            organizations = [
                org for org in result.organizacoes
                if all(term in _fold(f"{org.titulo or ''} {org.nome or ''} {org.descricao or ''}") for term in terms)
            ]
        if not organizations:
            return f"Nenhuma organização correspondente a **{nome}** na página {pagina}. O endpoint retorna busca aproximada; não exibirei correspondências parciais como se fossem exatas."
        lines = [f"**{len(organizations)} organização(ões) correspondente(s)**"]
        lines.extend(f"• {org.titulo or org.nome} · {org.qtdConjuntoDeDados or 'contagem indisponível'} datasets" for org in organizations)
        return "\n".join(lines)
