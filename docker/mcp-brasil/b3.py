"""B3: cotações de blue chips via brapi.dev."""

from __future__ import annotations

from _compat import feature_server, replace_tools
import os

from mcp_brasil.data.b3 import client as b3_client
from mcp_brasil.data.b3 import tools as b3_tools




def install(mcp) -> None:
    # Without a BRAPI_TOKEN, brapi.dev only exposes four sandbox tickers. Keep the
    # public blue-chips schema and return those explicitly as a partial result;
    # with a token, query each symbol separately to respect current per-request
    # limits across plan tiers.
    b3_server = feature_server("b3")
    if b3_server is None:
        return

    replace_tools(b3_server, "b3", ("blue_chips",))

    @b3_server.tool(name="blue_chips")
    async def blue_chips() -> str:
        """Cotações de blue chips; sem BRAPI_TOKEN, retorna apenas os quatro tickers de teste da brapi.dev."""
        results = []
        has_token = bool(os.environ.get("BRAPI_TOKEN", "").strip())
        free_tickers = {"PETR4", "VALE3", "ITUB4", "MGLU3"}
        tickers = b3_tools.BLUE_CHIPS if has_token else tuple(
            ticker for ticker in b3_tools.BLUE_CHIPS if ticker in free_tickers
        )
        for ticker in tickers:
            results.extend(await b3_client.cotacao(ticker))

        if not results:
            if not has_token:
                return "A brapi.dev não retornou os tickers de teste. Configure BRAPI_TOKEN para consultar as blue chips."
            return "Nenhuma cotação de blue chips foi retornada pela brapi.dev; verifique o token e o plano."

        rows = [
            (
                item.get("symbol") or "—",
                b3_tools.format_brl(float(item.get("regularMarketPrice") or 0)),
                b3_tools._fmt_pct(item.get("regularMarketChangePercent")),
                b3_tools.format_number_br(int(item.get("regularMarketVolume") or 0), 0),
            )
            for item in results
        ]
        table = b3_tools.markdown_table(["Ticker", "Preço", "Var.%", "Volume"], rows)
        limitation = "\n\nSem BRAPI_TOKEN: exibindo somente PETR4, VALE3, ITUB4 e MGLU3, disponíveis para teste sem chave."
        return f"**Blue chips B3 — {len(results)} ativo(s)**\n\n{table}{'' if has_token else limitation}"
