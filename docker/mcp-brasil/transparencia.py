"""Portal da Transparência compatibility adapter for the pinned MCP Brasil release."""

from __future__ import annotations

from _compat import ParametroInvalido, feature_server, replace_tools
from mcp_brasil.data.transparencia import client as transparencia_client
from mcp_brasil.data.transparencia import tools as transparencia_tools


def install(mcp) -> None:
    # The pinned upstream MCP Brasil client currently sends parameter names that
    # differ from the Portal da Transparência OpenAPI for aggregated expenses and
    # servants. Keep this compatibility layer local until the upstream mappings
    # are corrected; the wrappers below expose only filters the official routes
    # accept and require the documented minimum filters in the MCP schema.
    async def _transparencia_consultar_despesas_orgao(
        codigo_orgao: str,
        ano: int,
        pagina: int = 1,
    ):
        params = {"ano": ano, "orgao": codigo_orgao, "pagina": pagina}
        data = await transparencia_client._get(
            transparencia_client.DESPESAS_ORGAO_URL, params
        )
        return transparencia_client._safe_parse_list(
            data, transparencia_client._parse_despesa_orgao, "despesas-orgao"
        )


    async def _transparencia_consultar_despesas_funcional(
        ano: int,
        codigo_funcao: str,
        codigo_orgao: str | None = None,
        pagina: int = 1,
    ):
        if codigo_orgao:
            # A rota oficial /despesas/por-funcional-programatica não filtra por órgão.
            raise ParametroInvalido(
                "a consulta por função não filtra por órgão; use transparencia_consultar_despesas_orgao"
            )
        params = {"ano": ano, "funcao": codigo_funcao, "pagina": pagina}
        data = await transparencia_client._get(
            transparencia_client.DESPESAS_FUNCIONAL_URL, params
        )
        return transparencia_client._safe_parse_list(
            data, transparencia_client._parse_despesa_funcional, "despesas-funcional"
        )


    async def _transparencia_buscar_servidores_por_orgao(
        codigo_orgao: str,
        pagina: int = 1,
    ):
        params = {"orgaoLotacao": codigo_orgao, "pagina": pagina}
        data = await transparencia_client._get(
            transparencia_client.SERVIDORES_POR_ORGAO_URL, params
        )
        return transparencia_client._safe_parse_list(
            data, transparencia_client._parse_servidor_agregado, "servidores-por-orgao"
        )


    async def _transparencia_buscar_remuneracoes_servidores(
        mes_ano: int,
        cpf: str | None = None,
        id_servidor: int | None = None,
        pagina: int = 1,
    ):
        if not cpf and not id_servidor:
            raise ParametroInvalido("Informe cpf ou id_servidor, além do mês/ano (AAAAMM).")
        params = {"mesAno": mes_ano, "pagina": pagina}
        if cpf:
            params["cpf"] = transparencia_client._clean_cpf_cnpj(cpf)
        if id_servidor:
            params["id"] = id_servidor
        data = await transparencia_client._get(
            transparencia_client.SERVIDORES_REMUNERACAO_URL, params
        )
        return transparencia_client._safe_parse_list(
            data, transparencia_client._parse_remuneracao, "remuneracoes"
        )


    async def _transparencia_buscar_documentos_despesa(
        fase: int,
        data_emissao: str | None = None,
        codigo_favorecido: str | None = None,
        ano: int | None = None,
        unidade_gestora: str | None = None,
        gestao: str | None = None,
        pagina: int = 1,
    ):
        params = {"fase": fase, "pagina": pagina}
        if codigo_favorecido:
            if ano is None:
                raise ParametroInvalido("Informe o ano junto com o código do favorecido.")
            params.update({
                "codigoPessoa": transparencia_client._clean_cpf_cnpj(codigo_favorecido),
                "ano": ano,
            })
            if unidade_gestora:
                params["ug"] = unidade_gestora
            if gestao:
                params["gestao"] = gestao
            url = transparencia_client.DESPESAS_DOCUMENTOS_FAVORECIDO_URL
        else:
            if not data_emissao:
                raise ParametroInvalido("Informe data_emissao em DD/MM/AAAA ou codigo_favorecido com ano.")
            if not unidade_gestora and not gestao:
                raise ParametroInvalido("Para buscar documentos por data, informe também unidade_gestora ou gestao.")
            params["dataEmissao"] = data_emissao
            if unidade_gestora:
                params["unidadeGestora"] = unidade_gestora
            if gestao:
                params["gestao"] = gestao
            url = transparencia_client.DESPESAS_DOCUMENTOS_URL
        data = await transparencia_client._get(url, params)
        return transparencia_client._safe_parse_list(
            data, transparencia_client._parse_documento_despesa, "documentos-despesa"
        )


    async def _transparencia_buscar_viagens_orgao(
        codigo_orgao: str,
        data_ida_de: str,
        data_ida_ate: str,
        data_retorno_de: str,
        data_retorno_ate: str,
        pagina: int = 1,
    ):
        params = {
            "codigoOrgao": codigo_orgao,
            "dataIdaDe": data_ida_de,
            "dataIdaAte": data_ida_ate,
            "dataRetornoDe": data_retorno_de,
            "dataRetornoAte": data_retorno_ate,
            "pagina": pagina,
        }
        data = await transparencia_client._get(
            transparencia_client.VIAGENS_ORGAO_URL, params
        )
        return transparencia_client._safe_parse_list(
            data, transparencia_client._parse_viagem, "viagens-orgao"
        )


    def _transparencia_parse_brl(value):
        if value is None or isinstance(value, (int, float)):
            return value
        normalized = str(value).strip().replace(".", "").replace(",", ".")
        try:
            return float(normalized)
        except ValueError:
            return None


    _transparencia_original_parse_despesa_orgao = transparencia_client._parse_despesa_orgao
    _transparencia_original_parse_despesa_funcional = transparencia_client._parse_despesa_funcional
    _transparencia_original_parse_servidor_agregado = transparencia_client._parse_servidor_agregado
    _transparencia_original_parse_funcao_cargo = transparencia_client._parse_funcao_cargo
    _transparencia_original_parse_recurso = transparencia_client._parse_recurso
    _transparencia_original_parse_servidor = transparencia_client._parse_servidor
    _transparencia_original_parse_viagem = transparencia_client._parse_viagem


    def _transparencia_parse_despesa_orgao(raw):
        normalized = {
            **raw,
            "orgao": {"codigo": raw.get("codigoOrgao"), "nome": raw.get("orgao")},
            "valorEmpenhado": _transparencia_parse_brl(raw.get("empenhado")),
            "valorLiquidado": _transparencia_parse_brl(raw.get("liquidado")),
            "valorPago": _transparencia_parse_brl(raw.get("pago")),
        }
        return _transparencia_original_parse_despesa_orgao(normalized)


    def _transparencia_parse_despesa_funcional(raw):
        normalized = {
            **raw,
            "funcao": {"descricao": raw.get("funcao")},
            "subfuncao": {"descricao": raw.get("subfuncao")},
            "programa": {"descricao": raw.get("programa")},
            "acao": {"descricao": raw.get("acao")},
            "valorEmpenhado": _transparencia_parse_brl(raw.get("empenhado")),
            "valorLiquidado": _transparencia_parse_brl(raw.get("liquidado")),
            "valorPago": _transparencia_parse_brl(raw.get("pago")),
        }
        return _transparencia_original_parse_despesa_funcional(normalized)


    def _transparencia_parse_servidor_agregado(raw):
        orgao_codigo = raw.get("codOrgaoExercicioSiape") or raw.get("codOrgaoLotacaoSiape")
        orgao_nome = raw.get("nomOrgaoExercicioSiape") or raw.get("nomOrgaoLotacaoSiape")
        normalized = {
            **raw,
            "orgao": {"codigo": orgao_codigo, "nome": orgao_nome},
            "quantidade": raw.get("qntPessoas") or raw.get("qntVinculos"),
        }
        return _transparencia_original_parse_servidor_agregado(normalized)


    def _transparencia_parse_funcao_cargo(raw):
        normalized = {
            **raw,
            "nome": raw.get("descricaoFuncaoCargo") or raw.get("nome"),
            "tipo": raw.get("codigoFuncaoCargo") or raw.get("tipo"),
        }
        return _transparencia_original_parse_funcao_cargo(normalized)


    def _transparencia_parse_recurso(raw):
        ano_mes = str(raw.get("anoMes") or "")
        ano = int(ano_mes[:4]) if len(ano_mes) == 6 and ano_mes.isdigit() else raw.get("ano")
        mes = int(ano_mes[4:]) if len(ano_mes) == 6 and ano_mes.isdigit() else raw.get("mes")
        normalized = {
            **raw,
            "ano": ano,
            "mes": mes,
            "nomeFavorecido": raw.get("nomePessoa") or raw.get("nomeFavorecido"),
            "nomeOrgao": raw.get("nomeOrgao") or raw.get("nomeOrgaoSuperior"),
            "uf": raw.get("siglaUFPessoa") or raw.get("uf"),
        }
        return _transparencia_original_parse_recurso(normalized)


    def _transparencia_parse_servidor(raw):
        servidor = raw.get("servidor") or raw
        pessoa = servidor.get("pessoa") or {}
        normalized = {
            **servidor,
            "cpf": pessoa.get("cpfFormatado") or pessoa.get("cpf"),
            "nome": pessoa.get("nome"),
            "situacao": servidor.get("situacao"),
        }
        return _transparencia_original_parse_servidor(normalized)


    def _transparencia_parse_viagem(raw):
        beneficiario = raw.get("beneficiario") or {}
        orgao = raw.get("orgao") or {}
        cargo = raw.get("cargo") or raw.get("funcao") or {}
        cargo_descricao = cargo.get("descricao") if isinstance(cargo, dict) else cargo
        normalized = {
            **raw,
            "cpf": beneficiario.get("cpfFormatado"),
            "nome": beneficiario.get("nome"),
            "cargo": cargo_descricao or "—",
            "funcao": cargo_descricao or "—",
            "nomeOrgao": orgao.get("nome") if isinstance(orgao, dict) else orgao,
            "dataInicio": raw.get("dataInicioAfastamento"),
            "dataFim": raw.get("dataFimAfastamento"),
            "valorPassagens": raw.get("valorTotalPassagem"),
            "valorDiarias": raw.get("valorTotalDiarias"),
        }
        return _transparencia_original_parse_viagem(normalized)


    transparencia_client._parse_despesa_orgao = _transparencia_parse_despesa_orgao
    transparencia_client._parse_despesa_funcional = _transparencia_parse_despesa_funcional
    transparencia_client._parse_servidor_agregado = _transparencia_parse_servidor_agregado
    transparencia_client._parse_funcao_cargo = _transparencia_parse_funcao_cargo
    transparencia_client._parse_recurso = _transparencia_parse_recurso
    transparencia_client._parse_servidor = _transparencia_parse_servidor
    transparencia_client._parse_viagem = _transparencia_parse_viagem
    transparencia_client.consultar_despesas_orgao = _transparencia_consultar_despesas_orgao
    transparencia_client.consultar_despesas_funcional = _transparencia_consultar_despesas_funcional
    transparencia_client.buscar_servidores_por_orgao = _transparencia_buscar_servidores_por_orgao
    transparencia_client.buscar_remuneracoes_servidores = _transparencia_buscar_remuneracoes_servidores
    transparencia_client.buscar_documentos_despesa = _transparencia_buscar_documentos_despesa
    transparencia_client.buscar_viagens_orgao = _transparencia_buscar_viagens_orgao

    transparencia_server = feature_server("transparencia")
    if transparencia_server is None:
        return
    replace_tools(transparencia_server, "transparencia", (
        "consultar_despesas_orgao", "consultar_despesas_funcional", "buscar_remuneracoes_servidores",
        "buscar_documentos_despesa", "buscar_viagens_orgao",
    ))


    @transparencia_server.tool(name="consultar_despesas_orgao")
    async def _tool_consultar_despesas_orgao(
        codigo_orgao: str,
        ano: int,
        pagina: int = 1,
    ) -> str:
        """Consulta execução anual de despesas de um órgão federal.

        Args:
            codigo_orgao: Código SIAFI do órgão.
            ano: Ano de referência obrigatório.
            pagina: Página de resultados.
        """
        despesas = await transparencia_client.consultar_despesas_orgao(
            codigo_orgao=codigo_orgao, ano=ano, pagina=pagina
        )
        if not despesas:
            return f"Nenhuma despesa encontrada para o órgão '{codigo_orgao}' em {ano}."
        rows = [
            (
                item.orgao_codigo or "—",
                (item.orgao_nome or "—")[:40],
                transparencia_tools.format_brl(item.empenhado) if item.empenhado is not None else "—",
                transparencia_tools.format_brl(item.liquidado) if item.liquidado is not None else "—",
                transparencia_tools.format_brl(item.pago) if item.pago is not None else "—",
            )
            for item in despesas
        ]
        table = f"Despesas do órgão {codigo_orgao} em {ano} (página {pagina}):\n\n"
        return table + transparencia_tools.markdown_table(
            ["Código", "Órgão", "Empenhado", "Liquidado", "Pago"], rows
        ) + transparencia_tools._pagination_hint(len(despesas), pagina)


    @transparencia_server.tool(name="consultar_despesas_funcional")
    async def _tool_consultar_despesas_funcional(
        ano: int,
        codigo_funcao: str,
        pagina: int = 1,
    ) -> str:
        """Consulta despesas por função orçamentária no ano informado.

        Args:
            ano: Ano de referência.
            codigo_funcao: Código da função orçamentária (por exemplo, 10 para Saúde).
            pagina: Página de resultados.
        """
        despesas = await transparencia_client.consultar_despesas_funcional(
            ano=ano, codigo_funcao=codigo_funcao, pagina=pagina
        )
        if not despesas:
            return f"Nenhuma despesa funcional-programática encontrada para a função {codigo_funcao} em {ano}."
        rows = [
            (
                item.funcao or "—",
                (item.programa or "—")[:30],
                (item.acao or "—")[:30],
                transparencia_tools.format_brl(item.empenhado) if item.empenhado is not None else "—",
                transparencia_tools.format_brl(item.pago) if item.pago is not None else "—",
            )
            for item in despesas
        ]
        table = f"Despesas funcionais ({ano}, página {pagina}):\n\n"
        return table + transparencia_tools.markdown_table(
            ["Função", "Programa", "Ação", "Empenhado", "Pago"], rows
        ) + transparencia_tools._pagination_hint(len(despesas), pagina)


    @transparencia_server.tool(name="buscar_remuneracoes_servidores")
    async def _tool_buscar_remuneracoes_servidores(
        mes_ano: int,
        cpf: str | None = None,
        id_servidor: int | None = None,
        pagina: int = 1,
    ) -> str:
        """Consulta remuneração pública pelo CPF ou ID do servidor e mês AAAAMM.

        Args:
            mes_ano: Mês de referência no formato AAAAMM.
            cpf: CPF do servidor, quando essa forma de consulta for apropriada.
            id_servidor: ID público do servidor no Portal da Transparência.
            pagina: Página de resultados.
        """
        if not cpf and not id_servidor:
            return "Informe cpf ou id_servidor e o mês de referência no formato AAAAMM."
        remuneracoes = await transparencia_client.buscar_remuneracoes_servidores(
            cpf=cpf, id_servidor=id_servidor, mes_ano=mes_ano, pagina=pagina
        )
        if not remuneracoes:
            return "Nenhuma remuneração encontrada para os parâmetros informados."
        rows = [
            (
                (item.nome or "—")[:40],
                (item.orgao or "—")[:30],
                transparencia_tools.format_brl(item.remuneracao_basica)
                if item.remuneracao_basica is not None else "—",
                transparencia_tools.format_brl(item.remuneracao_apos_deducoes)
                if item.remuneracao_apos_deducoes is not None else "—",
            )
            for item in remuneracoes
        ]
        header = f"Remuneração de servidor ({mes_ano}, página {pagina}):\n\n"
        return header + transparencia_tools.markdown_table(
            ["Servidor", "Órgão", "Bruta", "Após deduções"], rows
        ) + transparencia_tools._pagination_hint(len(remuneracoes), pagina)


    @transparencia_server.tool(name="buscar_documentos_despesa")
    async def _tool_buscar_documentos_despesa(
        fase: int,
        data_emissao: str | None = None,
        codigo_favorecido: str | None = None,
        ano: int | None = None,
        unidade_gestora: str | None = None,
        gestao: str | None = None,
        pagina: int = 1,
    ) -> str:
        """Busca documentos de despesa por data ou favorecido.

        Use fase 1 para empenho, 2 para liquidação e 3 para pagamento. Para a
        busca geral, informe data_emissao em DD/MM/AAAA. Para restringir a um
        favorecido, informe codigo_favorecido e ano.
        """
        if codigo_favorecido and ano is None:
            return "Para buscar por favorecido, informe também o ano."
        if not codigo_favorecido and not data_emissao:
            return "Informe data_emissao em DD/MM/AAAA ou codigo_favorecido com ano."
        if not codigo_favorecido and not unidade_gestora and not gestao:
            return "Para buscar documentos por data, informe também unidade_gestora ou gestao."
        docs = await transparencia_client.buscar_documentos_despesa(
            fase=fase,
            data_emissao=data_emissao,
            codigo_favorecido=codigo_favorecido,
            ano=ano,
            unidade_gestora=unidade_gestora,
            gestao=gestao,
            pagina=pagina,
        )
        if not docs:
            return "Nenhum documento de despesa encontrado para os filtros informados."
        rows = [
            (
                item.codigo or "—",
                item.tipo or "—",
                item.data or "—",
                transparencia_tools.format_brl(item.valor) if item.valor is not None else "—",
                (item.favorecido or "—")[:30],
                (item.orgao or "—")[:25],
            )
            for item in docs
        ]
        return f"Documentos de despesa (página {pagina}):\n\n" + transparencia_tools.markdown_table(
            ["Código", "Tipo", "Data", "Valor", "Favorecido", "Órgão"], rows
        ) + transparencia_tools._pagination_hint(len(docs), pagina)


    @transparencia_server.tool(name="buscar_viagens_orgao")
    async def _tool_buscar_viagens_orgao(
        codigo_orgao: str,
        data_ida_de: str,
        data_ida_ate: str,
        data_retorno_de: str,
        data_retorno_ate: str,
        pagina: int = 1,
    ) -> str:
        """Busca viagens federais por órgão e janelas de ida e retorno.

        Todas as datas devem usar DD/MM/AAAA, conforme os filtros obrigatórios da API.
        """
        viagens = await transparencia_client.buscar_viagens_orgao(
            codigo_orgao=codigo_orgao,
            data_ida_de=data_ida_de,
            data_ida_ate=data_ida_ate,
            data_retorno_de=data_retorno_de,
            data_retorno_ate=data_retorno_ate,
            pagina=pagina,
        )
        if not viagens:
            return "Nenhuma viagem encontrada para os parâmetros informados."
        rows = [
            (
                (item.nome or "—")[:40],
                (item.orgao or "—")[:30],
                item.destino or "—",
                f"{item.data_inicio or '—'} a {item.data_fim or '—'}",
                transparencia_tools.format_brl(item.valor_diarias)
                if item.valor_diarias is not None else "—",
            )
            for item in viagens
        ]
        table = f"Viagens a serviço (página {pagina}):\n\n"
        return table + transparencia_tools.markdown_table(
            ["Nome", "Órgão", "Destino", "Período", "Diárias"], rows
        ) + transparencia_tools._pagination_hint(len(viagens), pagina)
