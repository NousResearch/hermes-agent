"""IBGE: agregados SIDRA com período e link oficial."""

from __future__ import annotations

from urllib.parse import quote

from _compat import ParametroInvalido, feature_server, replace_tools
from mcp_brasil.data.ibge import client as ibge_client
from mcp_brasil.data.ibge import tools as ibge_tools




def install(mcp) -> None:
    # Keep the upstream tool name and arguments, while returning the period and a
    # reproducible primary-source URL. Each MCP Brasil feature is mounted as a
    # separate provider, so replace the tool on the IBGE feature server itself.
    ibge_server = feature_server("ibge")
    if ibge_server is None:
        return

    replace_tools(ibge_server, "ibge", ("consultar_agregado",))

    @ibge_server.tool(name="consultar_agregado")
    async def ibge_consultar_agregado(
        indicador: str = "",
        agregado_id: int = 0,
        variavel_id: int = 0,
        nivel: str = "estado",
        localidade: str = "all",
        periodos: str = "-1",
        municipio: str = "",
    ) -> str:
        """Consulta indicadores agregados do IBGE e devolve período e link direto da API.

        Indicadores comuns: populacao, pib, pib_per_capita e area_territorial.
        O padrão retorna o período mais recente; use periodos='-6' ou anos explícitos
        para uma série histórica. Para outros agregados, informe agregado_id e variavel_id.
        Município: passe municipio com o código IBGE de 7 dígitos (ache com
        ibge_buscar_municipios). Ex.: indicador='populacao', municipio='3106200'.
        """
        municipio = (municipio or "").strip()
        if municipio:
            if not (municipio.isdigit() and len(municipio) == 7):
                raise ParametroInvalido("municipio deve ser o código IBGE de 7 dígitos; "
                                        "use ibge_buscar_municipios para obter o código pelo nome.")
            nivel, localidade = "municipio", municipio
        if indicador and indicador in ibge_tools.AGREGADOS_POPULARES:
            info = ibge_tools.AGREGADOS_POPULARES[indicador]
            agregado_id = int(info["id"])
            variavel_id = int(info["variavel"])
            if indicador == "pib_per_capita" and nivel != "pais":
                nivel, localidade = "pais", "all"

        if not agregado_id or not variavel_id:
            available = ", ".join(ibge_tools.AGREGADOS_POPULARES)
            return f"Informe indicador ({available}) ou agregado_id e variavel_id."

        nivel_codigo = ibge_client.NIVEIS_TERRITORIAIS.get(nivel)
        if nivel_codigo is None:
            allowed = ", ".join(ibge_client.NIVEIS_TERRITORIAIS)
            return f"Nível territorial inválido: {nivel}. Use: {allowed}."

        localidades = f"{nivel_codigo}[{localidade}]"
        url = (f"{ibge_client.AGREGADOS_URL}/{agregado_id}/periodos/"
               f"{quote(periodos, safe='|-')}/variaveis/{variavel_id}")
        payload = await ibge_client.http_get(url, params={"localidades": localidades})
        rows = []
        variable_name = ""
        if isinstance(payload, list):
            for variable in payload:
                if not isinstance(variable, dict):
                    continue
                variable_name = variable.get("variavel") or variable_name
                for result in variable.get("resultados", []):
                    for series in result.get("series", []):
                        name = (series.get("localidade") or {}).get("nome", "")
                        for period, value in (series.get("serie") or {}).items():
                            rows.append((str(period), str(name), str(value or "—")))

        if not rows:
            return "Nenhum dado encontrado para os parâmetros informados."

        # Return the human-readable SIDRA table page. The API URL responds with JSON;
        # clientes de chat costumam baixá-la como anexo .json em vez de abrir a tabela.
        source_url = f"https://sidra.ibge.gov.br/tabela/{agregado_id}"
        table = ibge_tools.markdown_table(["Período", "Localidade", "Valor"], rows)
        label = variable_name or str(agregado_id)
        return (f"{label} — fonte: IBGE/SIDRA, tabela {agregado_id}, variável {variavel_id}.\n"
                f"Tabela oficial no SIDRA: {source_url}\n\n{table}")
