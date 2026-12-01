"""TSE vote ranking override with explicit turn and national aggregation."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from _compat import feature_server, replace_tools
from mcp_brasil._shared.datasets import executar_query
from mcp_brasil._shared.formatting import format_number_br
from mcp_brasil.datasets import tse_votacao as dataset


TSE_PORTAL = "https://dadosabertos.tse.jus.br/"
VOTES = "TRY_CAST(qt_votos_nominais AS BIGINT)"


async def _top_votados(
    ctx: Context,
    cargo: str,
    ano: int | None,
    uf: str | None,
    turno: int,
    limite: int,
) -> str:
    if turno not in (1, 2):
        return "O turno deve ser 1 ou 2."
    limit = min(max(limite, 1), 100)
    scope = uf.strip().upper() if uf else None
    if scope in {"BR", "BRASIL"}:
        scope = None
    where = [
        "strip_accents(ds_cargo) ILIKE strip_accents(?)",
        "TRY_CAST(nr_turno AS INTEGER) = ?",
    ]
    params: list[Any] = [f"%{cargo.strip()}%", turno]
    if ano is not None:
        where.append("TRY_CAST(ano_eleicao AS INTEGER) = ?")
        params.append(ano)
    if scope:
        where.append("UPPER(TRIM(sg_uf)) = ?")
        params.append(scope)
    geographic = ", sg_uf, nm_ue" if scope else ""
    fields = ", sg_uf, nm_ue" if scope else ""
    sql = (
        "SELECT ano_eleicao, sq_candidato, nm_urna_candidato, sg_partido"
        f"{fields}, SUM({VOTES}) AS votos "
        f'FROM "{dataset.DATASET_TABLE}" WHERE {" AND ".join(where)} '
        "GROUP BY ano_eleicao, sq_candidato, nm_urna_candidato, sg_partido"
        f"{geographic} ORDER BY votos DESC NULLS LAST LIMIT {limit}"
    )
    await ctx.info(f"Ranking TSE de {cargo}, turno {turno}, UF {scope or 'BR'}")
    rows = await executar_query(dataset.DATASET_SPEC, sql, params)
    if not rows:
        return f"Sem votos encontrados para {cargo} (ano={ano or 'todos'}, turno={turno}, UF={scope or 'BR'})."
    heading = f"**TSE — {cargo} {ano or '(todos os anos)'}, turno {turno}, {scope or 'Brasil'}**"
    lines = [heading]
    for rank, row in enumerate(rows, 1):
        name = row.get("nm_urna_candidato") or "Candidato sem nome"
        party = row.get("sg_partido") or "partido não informado"
        votes = format_number_br(int(row.get("votos") or 0), 0)
        detail = f" · {party}"
        if scope:
            detail += f" · {row.get('nm_ue') or scope}"
        lines.append(f"{rank}. **{name}** — {votes} votos{detail}")
    source = f"{TSE_PORTAL}dataset/resultados-{ano}" if ano else TSE_PORTAL
    lines.extend(("", f"Fonte: [Dados Abertos do TSE]({source})"))
    return "\n".join(lines)


def install(mcp) -> None:
    server = feature_server("tse_votacao")
    if server is None:
        return
    replace_tools(server, "tse_votacao", ("top_votados_cargo",))

    @server.tool(name="top_votados_cargo")
    async def top_votados_cargo(
        ctx: Context,
        cargo: str = "PRESIDENTE",
        ano: int | None = None,
        uf: str | None = None,
        turno: int = 1,
        limite: int = 20,
    ) -> str:
        """Ranking por candidato; BR equivale a nacional e o turno é sempre explícito."""
        return await _top_votados(ctx, cargo, ano, uf, turno, limite)
