"""Jurisprudência: STJ (SCON) e TST com cartões compactos; STF e súmulas pelo upstream.

Falhas dos portais são tratadas pelo middleware comum (_guard.py), que
responde com aviso padronizado e link do tribunal, sem falso zero.
"""

from __future__ import annotations

import html
import re
import time
from urllib.parse import urlsplit


from _compat import ParametroInvalido, feature_server, replace_tools
from mcp_brasil._shared.http_client import http_get, http_post
from mcp_brasil.data.jurisprudencia import client as jurisprudencia_client
from mcp_brasil.data.jurisprudencia import tools as jurisprudencia_tools
from mcp_brasil.data.jurisprudencia.constants import (
    STJ_API_BASE,
    STJ_SEARCH_PARAMS,
)
from mcp_brasil.data.datajud import tools as datajud_tools


STJ_PORTAL = "https://scon.stj.jus.br/SCON/"
TST_PORTAL = "https://jurisprudencia.tst.jus.br/"
TST_BACKEND_HOSTS = {"jurisprudencia-backend.tst.jus.br", "jurisprudencia-backend2.tst.jus.br"}
_tst_backend_base: str | None = None


def _tst_result_excerpt(result: dict, query: str, max_chars: int = 300) -> str:
    raw = result.get("txtEmentaHighlight") or result.get("ementa") or result.get("ementaHtml")
    text = html.unescape(re.sub(r"<[^>]*>", " ", raw or ""))
    text = re.sub(r"\s+", " ", text).strip()
    lowered = text.casefold()
    terms = [query.strip().strip('"\'').casefold()]
    terms.extend(term.casefold() for term in re.findall(r"[\wÀ-ÿ]{4,}", query))
    position = next((lowered.find(term) for term in terms if term and lowered.find(term) >= 0), 0)
    start = max(0, position - 100)
    excerpt = text[start:start + max_chars]
    if start:
        excerpt = "…" + excerpt
    if start + max_chars < len(text):
        excerpt += "…"
    return excerpt


def _datajud_lista_compacta(headers, rows) -> str:
    """Render DataJud tables as short stacked records that fit mobile chat."""
    lines = []
    for row in rows[:8]:
        values = [str(value or "—").replace("\n", " ").replace("|", " ") for value in row]
        labels = list(headers)
        if not values:
            continue
        title = values[0]
        if len(values) > 1:
            title += f" · {values[1]}"
        lines.append(f"• **{title}**")
        details = [f"{labels[index]}: {value}" for index, value in enumerate(values[2:], 2) if value != "—"]
        if details:
            lines.append("  " + " · ".join(details))
    if len(rows) > 8:
        lines.append(f"Exibindo 8 de {len(rows)} registros.")
    if lines:
        lines.append("Fonte: [DataJud — CNJ](https://datajud-wiki.cnj.jus.br/api-publica/)")
    return "\n".join(lines)


def install(mcp) -> None:
    datajud_tools.markdown_table = _datajud_lista_compacta
    server = feature_server("jurisprudencia")
    if server is None:
        return
    replace_tools(server, "jurisprudencia", ("buscar_jurisprudencia_stj", "buscar_jurisprudencia_tst"))

    @server.tool(name="buscar_jurisprudencia_stj")
    async def buscar_jurisprudencia_stj(query: str, pagina: int = 1, tamanho: int = 10) -> str:
        """Consulta SCON uma vez por página e retorna até cinco decisões em cartões compactos."""
        if pagina < 1:
            raise ParametroInvalido("pagina deve ser maior ou igual a 1")
        page_size = min(max(tamanho, 1), 5)
        params = {
            **STJ_SEARCH_PARAMS,
            "livre": query,
            "b": "ACOR",
            "tp": "T",
            "l": str(page_size),
            "i": str((pagina - 1) * page_size + 1),
            "tipo_visualizacao": "RESUMO",
        }
        data = await jurisprudencia_client._get(STJ_API_BASE, params)
        if not isinstance(data, dict) or not isinstance(data.get("documentos"), list):
            return f"O SCON não retornou uma resposta de pesquisa válida. Consulte o [portal oficial]({STJ_PORTAL})."
        raw_records = data["documentos"]
        if not raw_records:
            return f"Nenhum acórdão localizado para “{query}”. Fonte: [SCON/STJ]({STJ_PORTAL})"
        records = [
            jurisprudencia_client._parse_stj_resultado(item)
            for item in raw_records[:page_size]
            if isinstance(item, dict)
        ]
        lines = [f"**STJ · {query}** · {len(records)} resultado(s)"]
        for index, result in enumerate(records, start=(pagina - 1) * page_size + 1):
            ident = " ".join(value for value in (result.classe, result.numero_processo) if value)
            lines.append(f"{index}. **{ident or 'Acórdão'}** · {result.data_julgamento or 'data não informada'}")
            lines.append(f"  Rel. {result.relator or 'não informado'} · {result.orgao_julgador or 'órgão não informado'}")
            if result.ementa:
                lines.append(f"  {jurisprudencia_tools._format_ementa(result.ementa, 280)}")
            if result.url:
                lines.append(f"  [Abrir decisão]({result.url})")
        if len(records) == page_size:
            lines.append(f"Página {pagina} · próxima: pagina={pagina + 1}.")
        lines.append(f"Fonte: [Pesquisa de jurisprudência do STJ]({STJ_PORTAL})")
        return "\n".join(lines)

    @server.tool(name="buscar_jurisprudencia_tst")
    async def buscar_jurisprudencia_tst(query: str, pagina: int = 1, tamanho: int = 10) -> str:
        """Busca acórdãos na API do portal oficial e limita páginas a cinco cartões."""
        global _tst_backend_base
        if pagina < 1:
            raise ParametroInvalido("pagina deve ser maior ou igual a 1")
        page_size = min(max(tamanho, 1), 5)
        try:
            if not _tst_backend_base:
                config = await http_get(f"{TST_PORTAL}config.json")
                base_url = str(config.get("base_url") or "").rstrip("/")
                parsed = urlsplit(base_url)
                if parsed.scheme != "https" or parsed.hostname not in TST_BACKEND_HOSTS:
                    raise ValueError("O host publicado pelo TST não foi reconhecido.")
                _tst_backend_base = base_url
            start = (pagina - 1) * page_size + 1
            payload = {
                "ou": "", "e": "", "termoExato": "", "naoContem": "",
                "ementa": query, "dispositivo": "",
                "numeracaoUnica": {"numero": "", "ano": "", "digito": "", "orgao": "5", "tribunal": "", "vara": ""},
                "orgaosJudicantes": [], "ministros": [], "convocados": [], "classesProcessuais": [],
                "codigosClassesPrecedentes": [], "indicadores": [], "assuntos": [],
                "tipos": ["ACORDAO"], "orgao": "TST",
                "publicacaoInicial": None, "publicacaoFinal": None,
                "julgamentoInicial": None, "julgamentoFinal": None, "ordenacao": "data",
            }
            data = await http_post(
                f"{_tst_backend_base}/rest/pesquisa-textual/{start}/{page_size}",
                json_body=payload,
                params={"a": str(time.time_ns())},
            )
        except Exception:
            _tst_backend_base = None  # força redescoberta do host na próxima chamada
            raise
        records = data.get("registros", []) if isinstance(data, dict) else []
        total = data.get("totalRegistros", 0) if isinstance(data, dict) else 0
        if not records:
            return f"Nenhum acórdão localizado para “{query}”. Fonte: [TST]({TST_PORTAL})"
        lines = [f"**TST · {query}** · {total:,} resultado(s)".replace(",", ".")]
        for index, item in enumerate(records[:page_size], start=start):
            result = item.get("registro", {}) if isinstance(item, dict) else {}
            number = result.get("numFormatado") or result.get("numero") or "Processo não informado"
            number = re.sub(r"^([A-Z]+)-\1\s+-", r"\1 -", str(number))
            date_value = result.get("dtaJulgamento") or result.get("dtaPublicacao") or "data não informada"
            organ = (result.get("orgaoJudicante") or {}).get("descricao") or "TST"
            relator = result.get("nomRelator") or "não informado"
            excerpt = _tst_result_excerpt(result, query)
            lines.append(f"{index}. **{number}** · {date_value}\n  {organ} · Rel. {relator}\n  {excerpt}")
        if total > start + len(records) - 1:
            lines.append(f"Página {pagina} · próxima: pagina={pagina + 1}.")
        lines.append(f"Fonte: [Pesquisa de jurisprudência do TST]({TST_PORTAL})")
        return "\n".join(lines)
