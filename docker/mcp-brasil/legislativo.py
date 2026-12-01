"""Câmara e Senado: parsers atualizados e ferramentas de perfil, despesas e matérias."""

from __future__ import annotations

import _http
from _compat import feature_server, replace_tools
import re
import asyncio
from datetime import date
from urllib.error import URLError
from urllib.parse import quote, urlencode

from mcp_brasil.data.camara import client as camara_client
from mcp_brasil.data.camara import tools as camara_tools
from mcp_brasil.data.senado import client as senado_client
from mcp_brasil.data.senado.constants import SENADO_API_BASE
from mcp_brasil.data.senado.schemas import MateriaResumo

async def _senado_legislatura_vigente():
    data = await senado_client._get(senado_client.LEGISLATURA_URL)
    raw = senado_client._deep_get(data, "ListaLegislatura", "Legislaturas", "Legislatura")
    legislaturas = senado_client._ensure_list(raw)
    today = date.today().isoformat()
    vigente = next(
        (item for item in legislaturas
         if item.get("DataInicio", "9999") <= today <= item.get("DataFim", "0000")),
        None,
    )
    return senado_client._parse_legislatura(vigente) if vigente else None

def _parse_materia_resumo(raw: dict) -> MateriaResumo:
    """Map current Dados Abertos keys while retaining compatibility with older responses."""
    numero = raw.get("Numero") or raw.get("NumeroMateria")
    if numero is not None:
        numero = str(numero).lstrip("0") or "0"
    return MateriaResumo(
        codigo=_as_text(raw.get("Codigo") or raw.get("CodigoMateria")),
        sigla_tipo=_as_text(
            raw.get("Sigla")
            or raw.get("SiglaTipoMateria")
            or raw.get("DescricaoSubtipoMateria")
        ),
        numero=_as_text(numero),
        ano=_as_text(raw.get("Ano") or raw.get("AnoMateria")),
        ementa=_as_text(
            raw.get("Ementa")
            or raw.get("EmentaMateria")
            or (raw.get("DadosBasicosMateria") or {}).get("EmentaMateria")
        ),
        data_apresentacao=_as_text(raw.get("Data") or raw.get("DataApresentacao")),
        autor=_as_text(raw.get("Autor") or raw.get("NomeAutor")),
        situacao=_as_text(
            raw.get("Situacao")
            or raw.get("DescricaoSituacao")
            or _nested(raw, "SituacaoAtual", "Autuacoes", "Situacao", "DescricaoSituacao")
        ),
    )

def _as_text(value: object) -> str | None:
    return None if value is None else str(value)

def _nested(value: object, *keys: str) -> object | None:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value

_parse_materia_detalhe = senado_client._parse_materia_detalhe

def _parse_materia_detalhe_atual(raw: dict) -> senado_client.MateriaDetalhe:
    """Map the Senate detail service's current IdentificacaoMateria/DadosBasicosMateria shape."""
    materia = _nested(raw, "DetalheMateria", "Materia") or raw
    identificacao = materia.get("IdentificacaoMateria") or {}
    if not identificacao:
        return _parse_materia_detalhe(raw)
    dados = materia.get("DadosBasicosMateria") or {}
    numero = identificacao.get("NumeroMateria")
    numero = str(numero).lstrip("0") or "0" if numero is not None else None
    tramitando = identificacao.get("IndicadorTramitando")
    situacao = "Em tramitação" if tramitando == "Sim" else "Fora de tramitação" if tramitando == "Não" else None
    origem = materia.get("OrigemMateria") or {}
    return senado_client.MateriaDetalhe(
        codigo=identificacao.get("CodigoMateria"),
        sigla_tipo=identificacao.get("SiglaSubtipoMateria") or identificacao.get("DescricaoSubtipoMateria"),
        numero=numero,
        ano=identificacao.get("AnoMateria"),
        ementa=dados.get("EmentaMateria"),
        ementa_completa=dados.get("ExplicacaoEmentaMateria"),
        data_apresentacao=dados.get("DataApresentacao"),
        autor=dados.get("Autor"),
        situacao=situacao,
        casa_origem=origem.get("SiglaCasaOrigem") or dados.get("CasaIniciadoraNoLegislativo"),
    )

async def _tramitacao_materia_atual(codigo: str) -> list[senado_client.Tramitacao]:
    """Read current Senado InformeLegislativo records from the movements service."""
    data = await senado_client._get(f"{senado_client.MATERIA_URL}/movimentacoes/{codigo}")
    autuacoes = _nested(data, "MovimentacaoMateria", "Materia", "Autuacoes", "Autuacao")
    events: list[senado_client.Tramitacao] = []
    for autuacao in senado_client._ensure_list(autuacoes):
        informes = _nested(autuacao, "InformesLegislativos", "InformeLegislativo")
        for informe in senado_client._ensure_list(informes):
            local = informe.get("Local") or {}
            situacao = informe.get("SituacaoIniciada") or {}
            events.append(senado_client.Tramitacao(
                data=informe.get("Data"),
                descricao=informe.get("Descricao"),
                local=local.get("SiglaLocal") or local.get("NomeLocal"),
                situacao=situacao.get("DescricaoSituacao") or situacao.get("SiglaSituacao"),
            ))
    return events

def _parse_deputado(raw: dict) -> camara_client.Deputado:
    """Map current Câmara detail responses, where active status is nested."""
    status = raw.get("ultimoStatus") or {}
    gabinete = status.get("gabinete") or {}
    return camara_client.Deputado(
        id=raw.get("id") or status.get("id"),
        nome=status.get("nomeEleitoral") or status.get("nome") or raw.get("nome") or raw.get("nomeCivil"),
        sigla_partido=status.get("siglaPartido") or raw.get("siglaPartido"),
        sigla_uf=status.get("siglaUf") or raw.get("siglaUf"),
        email=status.get("email") or gabinete.get("email") or raw.get("email"),
        foto=status.get("urlFoto") or raw.get("urlFoto"),
        legislatura=status.get("idLegislatura") or raw.get("idLegislatura"),
    )

def _senador_telefone(raw: dict) -> str | None:
    telefones = _nested(raw, "Parlamentar", "Telefones", "Telefone")
    if isinstance(telefones, dict):
        telefones = [telefones]
    if isinstance(telefones, list):
        for telefone in telefones:
            numero = telefone.get("NumeroTelefone") if isinstance(telefone, dict) else None
            if numero:
                return str(numero)
    return None

_parse_senador_detalhe = senado_client._parse_senador_detalhe

def _parse_senador_detalhe_telefone(raw: dict) -> senado_client.SenadorDetalhe:
    detalhe = _parse_senador_detalhe(raw)
    if detalhe.telefone:
        return detalhe
    telefone = _senador_telefone(raw)
    return detalhe.model_copy(update={"telefone": telefone})

_parse_votacao_resumo = senado_client._parse_votacao_resumo

def _parse_votacao_resumo_atual(raw: dict) -> senado_client.VotacaoResumo:
    """Map the Senate's current nested plenary date and the senator's own vote."""
    parsed = _parse_votacao_resumo(raw)
    sessao = raw.get("SessaoPlenaria") or {}
    return parsed.model_copy(update={
        "data": parsed.data or sessao.get("DataSessao"),
        "resultado": raw.get("SiglaDescricaoVoto") or parsed.resultado or raw.get("DescricaoResultado"),
    })

_parse_relatoria = senado_client._parse_relatoria

def _parse_relatoria_atual(raw: dict) -> senado_client.Relatoria:
    """Accept field names returned by the live Senate relatorias endpoint."""
    parsed = _parse_relatoria(raw)
    tramitando = raw.get("tramitando")
    current = tramitando is True or str(tramitando or "").strip().casefold() in {"s", "sim", "true", "1"}
    finished = str(tramitando or "").strip().casefold() in {"n", "não", "nao", "false", "0"}
    return parsed.model_copy(update={
        "identificacao": parsed.identificacao or raw.get("identificacaoProcesso"),
        "ementa": parsed.ementa or raw.get("ementaProcesso"),
        "autor": parsed.autor or raw.get("nomeParlamentar") or raw.get("nomeCompleto"),
        "tramitando": parsed.tramitando if parsed.tramitando is not None else (True if current else False if finished else None),
    })

_SENADO_ADMIN_BASE = "https://adm.senado.gov.br/adm-dadosabertos"

def _senado_admin_request(path: str, params: dict | None = None) -> dict:
    query = f"?{urlencode(params)}" if params else ""
    payload = _http.get_json(f"{_SENADO_ADMIN_BASE}{path}{query}", timeout=30)
    if not isinstance(payload, dict):
        raise ValueError("resposta da API administrativa do Senado não está no formato esperado")
    return payload

async def _senado_admin_get(path: str, params: dict | None = None) -> dict:
    return await asyncio.to_thread(_senado_admin_request, path, params)


def install(mcp) -> None:
    senado_client.legislatura_atual = _senado_legislatura_vigente

    senado_client._parse_materia_resumo = _parse_materia_resumo

    senado_client._parse_materia_detalhe = _parse_materia_detalhe_atual

    senado_client.tramitacao_materia = _tramitacao_materia_atual

    camara_client._parse_deputado = _parse_deputado

    senado_client._parse_senador_detalhe = _parse_senador_detalhe_telefone

    senado_client._parse_votacao_resumo = _parse_votacao_resumo_atual

    senado_client._parse_relatoria = _parse_relatoria_atual

    @mcp.tool
    async def camara_perfil_deputado_completo(deputado_id: int) -> str:
        """Retorna perfil parlamentar e dados públicos do gabinete de um deputado federal."""
        raw = await camara_client._get(f"{camara_client.DEPUTADOS_URL}/{deputado_id}")
        if not isinstance(raw, dict):
            return f"Deputado com ID {deputado_id} não encontrado na API da Câmara."
        status = raw.get("ultimoStatus") or {}
        gabinete = status.get("gabinete") or {}
        lines = [
            f"**{status.get('nomeEleitoral') or status.get('nome') or raw.get('nomeCivil') or 'Deputado'}**",
            f"- Nome civil: {raw.get('nomeCivil') or '—'}",
            f"- Partido/UF: {status.get('siglaPartido') or '—'} / {status.get('siglaUf') or '—'}",
            f"- Situação: {status.get('situacao') or '—'}; condição: {status.get('condicaoEleitoral') or '—'}",
            f"- Legislatura: {status.get('idLegislatura') or '—'}; início: {status.get('data') or '—'}",
            f"- Gabinete: {gabinete.get('nome') or '—'}, prédio {gabinete.get('predio') or '—'}, sala {gabinete.get('sala') or '—'}",
            f"- Telefone: {gabinete.get('telefone') or '—'}",
            f"- Email: {status.get('email') or gabinete.get('email') or '—'}",
            f"- Naturalidade: {raw.get('municipioNascimento') or '—'} / {raw.get('ufNascimento') or '—'}; escolaridade: {raw.get('escolaridade') or '—'}",
            f"- Foto: {status.get('urlFoto') or '—'}",
            f"- Fonte: {raw.get('uri') or f'{camara_client.DEPUTADOS_URL}/{deputado_id}'}",
        ]
        return "\n".join(lines)

    @mcp.tool
    async def senado_perfil_senador_completo(codigo: str) -> str:
        """Retorna perfil público, contato, dados de mandato e página oficial do senador."""
        if not codigo.isdigit():
            return "Informe o código numérico do senador retornado pela lista oficial."
        raw = await senado_client._get(f"{senado_client.SENADORES_URL}/{codigo}")
        detalhe = _nested(raw, "DetalheParlamentar", "Parlamentar")
        if not isinstance(detalhe, dict):
            return f"Senador com código {codigo} não encontrado na API do Senado."
        identidade = detalhe.get("IdentificacaoParlamentar") or {}
        basicos = detalhe.get("DadosBasicosParlamentar") or {}
        telefones = detalhe.get("Telefones", {}).get("Telefone", [])
        if isinstance(telefones, dict):
            telefones = [telefones]
        telefone = next((t.get("NumeroTelefone") for t in telefones if isinstance(t, dict) and t.get("NumeroTelefone")), None)
        mandato = detalhe.get("UltimoMandato") or {}
        primeiro = mandato.get("PrimeiroExercicio") or {}
        segundo = mandato.get("SegundoExercicio") or {}
        admin_record: dict = {}
        admin_note: str | None = None
        try:
            admin_payload = await _senado_admin_get(f"/api/v1/senadores/{quote(codigo, safe='')}")
            admin_rows = admin_payload.get("data")
            if str(admin_payload.get("statusCode")) == "200" and isinstance(admin_rows, list) and admin_rows and isinstance(admin_rows[0], dict):
                admin_record = admin_rows[0]
            else:
                admin_note = "dados administrativos complementares indisponíveis"
        except (URLError, TimeoutError, ValueError) as exc:
            admin_note = f"dados administrativos complementares indisponíveis: {exc}"
        mandate_text = admin_record.get("mandato") or " / ".join(
            value for value in (primeiro.get("DataInicio"), segundo.get("DataFim")) if value
        ) or "não informado pela fonte"
        admin_phone = admin_record.get("telefones")
        address = admin_record.get("endereco") or basicos.get("EnderecoParlamentar") or "—"
        lines = [
            f"**{admin_record.get('nomeParlamentar') or identidade.get('NomeParlamentar') or 'Senador'}**",
            f"- Nome completo: {identidade.get('NomeCompletoParlamentar') or '—'}",
            f"- Partido/UF: {admin_record.get('partido') or identidade.get('SiglaPartidoParlamentar') or '—'} / {admin_record.get('uf') or identidade.get('UfParlamentar') or '—'}",
            f"- Situação: {admin_record.get('titularSuplente') or '—'}",
            f"- Mandato: {mandate_text}",
            f"- Naturalidade: {basicos.get('Naturalidade') or '—'} / {basicos.get('UfNaturalidade') or '—'}",
            f"- Email: {admin_record.get('email') or identidade.get('EmailParlamentar') or '—'}; telefone: {admin_phone or telefone or '—'}",
            f"- Endereço parlamentar: {address}",
            f"- Página: {identidade.get('UrlPaginaParlamentar') or '—'}",
            f"- Foto: {identidade.get('UrlFotoParlamentar') or '—'}",
            f"- Fonte: https://legis.senado.leg.br/dadosabertos/senador/{codigo}",
            f"- Dados administrativos: {_SENADO_ADMIN_BASE}/api/v1/senadores/{quote(codigo, safe='')}",
        ]
        if admin_note:
            lines.append(f"- Observação: {admin_note}")
        return "\n".join(lines)

    @mcp.tool
    async def senado_despesas_senador(codigo: int, ano: int | None = None) -> str:
        """Consulta gastos agrupados de um senador na API administrativa oficial do Senado.

        Retorna totais da CEAPS, despesas fora da cota, benefícios e quadro de pessoal.
        Omissão do ano consulta o exercício mais recente disponibilizado pelo Senado.
        """
        if codigo < 1:
            return "Informe um código parlamentar positivo do Senado."
        path = f"/api/v1/senadores/{codigo}/recursos-utilizados"
        params = {"ano": ano} if ano is not None else None
        url = f"{_SENADO_ADMIN_BASE}{path}" + (f"?{urlencode(params)}" if params else "")

        try:
            payload = await _senado_admin_get(path, params)
        except (URLError, TimeoutError) as exc:
            return f"O Senado não respondeu à consulta de despesas: {exc}"
        except ValueError as exc:
            return f"Não foi possível interpretar a resposta de despesas do Senado: {exc}"

        if str(payload.get("statusCode")) != "200":
            return f"A API de despesas do Senado respondeu {payload.get('statusCode', 'sem código')}: {payload.get('msg') or 'erro sem detalhe'}"
        records = payload.get("data")
        if not isinstance(records, list) or not records:
            return f"A API do Senado não retornou gastos para o código {codigo} no ano informado."
        record = records[0]
        parlamentar = record.get("parlamentar") or {}
        cotas = record.get("cotas") or {}
        fora_cota = record.get("gastosNaoInclusos") or {}

        def money(value: object) -> str:
            try:
                return f"R$ {float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            except (TypeError, ValueError):
                return "—"

        def expense_table(title: str, section: dict) -> list[str]:
            lines = [f"**{title}**", "| Categoria | Valor |", "|---|---:|"]
            for item in section.get("despesas", []):
                if isinstance(item, dict):
                    category = str(item.get("recurso") or "—").replace("|", "\\|").replace("\n", " ")
                    lines.append(f"| {category} | {money(item.get('valor'))} |")
            lines.append(f"**Total: {money(section.get('totalValor'))}**")
            return lines

        result_year = record.get("ano") or ano or "mais recente"
        lines = [
            f"**Gastos de {parlamentar.get('nome') or f'senador {codigo}'} — {result_year}**",
            f"Partido/UF: {parlamentar.get('partido') or '—'} / {parlamentar.get('estado') or '—'}",
            "",
            *expense_table("CEAPS — despesas dentro da cota", cotas),
            "",
            *expense_table("Despesas fora da cota", fora_cota),
        ]
        benefits = record.get("beneficios") or []
        if benefits:
            lines.extend(("", "**Benefícios**"))
            lines.extend(f"- {item.get('beneficio') or '—'}: {item.get('utilizacao') or '—'}" for item in benefits if isinstance(item, dict))
        personnel = record.get("pessoal") or []
        if personnel:
            lines.extend(("", "**Quadro de pessoal**"))
            lines.extend(
                f"- {item.get('local') or '—'}: {item.get('quantidadeTotalEscritorio') or item.get('quantidade') or 0} vínculo(s)"
                for item in personnel if isinstance(item, dict)
            )
        lines.extend(("", f"Fonte: {url}"))
        return "\n".join(lines)

    @mcp.tool
    async def senado_consultar_materia(consulta: str) -> str:
        """Pesquisa processos legislativos do Senado por identificador ou assunto; informa situação e links oficiais."""
        match = re.search(r"\b([A-Z]{2,5})\s*(\d+)\s*/\s*(\d{4})\b", consulta, re.IGNORECASE)
        if match:
            params = {"sigla": match.group(1).upper(), "numero": match.group(2), "ano": int(match.group(3))}
        else:
            params = {"termo": consulta.strip()}
        records = await senado_client._get(f"{SENADO_API_BASE}/processo", params)
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list) or not records:
            return "Nenhuma matéria encontrada no Senado para esses critérios."
        lines = [f"**Senado — {min(len(records), 5)} projeto(s)/matéria(s)**"]
        for item in records[:5]:
            if not isinstance(item, dict):
                continue
            ident = item.get("identificacao") or "Matéria sem identificação"
            status = item.get("situacaoAtual") or "Situação não informada"
            date_text = item.get("dataApresentacao") or "Data não informada"
            link = f"{SENADO_API_BASE}/processo/{item.get('id')}" if item.get("id") else item.get("urlDocumento")
            lines.extend(("", f"**Projeto/matéria: {ident}**", str(item.get("apelido") or item.get("ementa") or "Ementa não informada"),
                          f"Situação: {status} · apresentado em {date_text}"))
            if item.get("autoria"):
                lines.append(f"Autoria: {item['autoria']}")
            if link:
                lines.append(f"Fonte: {link}")
            if item.get("urlDocumento") and item.get("urlDocumento") != link:
                lines.append(f"Documento: {item['urlDocumento']}")
        return "\n".join(lines)

    @mcp.tool
    async def camara_consultar_gastos(consulta: str) -> str:
        """Busca despesas da Câmara. Exemplos: 'deputado 74646, janeiro de 2024' ou 'ID 74646 ano 2024 mês 1'."""
        id_match = re.search(r"(?:id|deputado)\D{0,16}(\d{4,})", consulta, re.IGNORECASE)
        if not id_match:
            id_match = re.search(r"\b(\d{5,})\b", consulta)
        if not id_match:
            return "Informe o ID numérico do deputado (por exemplo: deputado 74646)."
        deputado_id = int(id_match.group(1))
        year_match = re.search(r"\b(20\d{2})\b", consulta)
        month_match = re.search(r"(?:m[eê]s|mes|month)\s*(?:n[ºo.]?\s*)?(\d{1,2})\b", consulta, re.IGNORECASE)
        if not month_match:
            month_match = re.search(r"\b(\d{1,2})\s*/\s*20\d{2}\b", consulta)
        month_names = {
            "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
            "maio": 5, "junho": 6, "julho": 7, "agosto": 8, "setembro": 9,
            "outubro": 10, "novembro": 11, "dezembro": 12,
        }
        named_month = next((number for name, number in month_names.items() if re.search(rf"\b{name}\b", consulta, re.IGNORECASE)), None)
        ano = int(year_match.group(1)) if year_match else None
        mes = int(month_match.group(1)) if month_match else named_month
        return await camara_tools.despesas_deputado(deputado_id=deputado_id, ano=ano, mes=mes)

    _install_senado()
    _install_camara()


def _install_senado() -> None:
    senado_server = feature_server("senado")
    if senado_server is None:
        return

    replace_tools(senado_server, "senado", ("buscar_materia",))

    replace_tools(senado_server, "senado", ("detalhe_materia",))

    @senado_server.tool(name="buscar_materia")
    async def senado_buscar_materia_atualizada(
        sigla_tipo: str | None = None,
        numero: str | None = None,
        ano: str | None = None,
        keywords: str | None = None,
        tramitando: bool = False,
    ) -> str:
        """Busca matérias no endpoint atual de processos legislativos do Senado; retorna resultados compactos com link oficial."""
        params: dict[str, object] = {}
        if sigla_tipo:
            params["sigla"] = sigla_tipo.upper()
        if numero:
            params["numero"] = numero
        if ano:
            params["ano"] = int(ano)
        if keywords:
            params["termo"] = keywords
        if tramitando:
            params["tramitando"] = "S"
        records = await senado_client._get(f"{SENADO_API_BASE}/processo", params)
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list) or not records:
            return "Nenhuma matéria encontrada no Senado para esses filtros."
        lines = [f"**Senado — {min(len(records), 5)} projeto(s)/matéria(s)**"]
        for item in records[:5]:
            if not isinstance(item, dict):
                continue
            ident = item.get("identificacao") or "Matéria sem identificação"
            summary = item.get("apelido") or item.get("ementa") or "Ementa não informada"
            status = item.get("situacaoAtual") or "Situação não informada"
            link = f"{SENADO_API_BASE}/processo/{item.get('id')}" if item.get("id") else item.get("urlDocumento")
            lines.extend(("", f"**Projeto/matéria: {ident}** — {summary}", f"Situação: {status}"))
            if item.get("autoria"):
                lines.append(f"Autoria: {item['autoria']}")
            if link:
                lines.append(f"Fonte: {link}")
        return "\n".join(lines)

    @senado_server.tool(name="detalhe_materia")
    async def senado_detalhe_materia_atualizado(codigo: str) -> str:
        """Obtém detalhes do processo legislativo pelo ID do processo ou pela sigla/número/ano da matéria."""
        code = codigo.strip()
        match = re.fullmatch(r"([A-Z]{2,5})\s*(\d+)\s*/\s*(\d{4})", code, re.IGNORECASE)
        params: dict[str, object] = {}
        if match:
            params = {"sigla": match.group(1).upper(), "numero": match.group(2), "ano": int(match.group(3))}
            records = await senado_client._get(f"{SENADO_API_BASE}/processo", params)
            item = records[0] if isinstance(records, list) and records else None
            process_id = item.get("id") if isinstance(item, dict) else None
        else:
            process_id = int(code) if code.isdigit() else None
            item = None
        if process_id:
            item = await senado_client._get(f"{SENADO_API_BASE}/processo/{process_id}")
        if not isinstance(item, dict):
            return f"Matéria/processo '{codigo}' não encontrado no Senado."
        document = item.get("documento") if isinstance(item.get("documento"), dict) else {}
        content = item.get("conteudo") if isinstance(item.get("conteudo"), dict) else {}
        lines = [f"**{item.get('identificacao') or codigo}**"]
        if item.get("apelido"):
            lines.append(f"{item['apelido']}")
        lines.extend((f"Ementa: {content.get('ementa') or item.get('ementa') or '—'}",
                      f"Situação: {item.get('situacaoAtual') or '—'}",
                      f"Tramitando: {item.get('tramitando') or '—'}"))
        if item.get("dataSituacaoAtual"):
            lines.append(f"Atualizada em: {item['dataSituacaoAtual']}")
        if item.get("resumoAutoria"):
            lines.append(f"Autoria: {item['resumoAutoria']}")
        lines.append(f"Fonte: {SENADO_API_BASE}/processo/{item.get('id')}")
        if document.get("url"):
            lines.append(f"Documento: {document['url']}")
        return "\n".join(lines)


def _install_camara() -> None:
    camara_server = feature_server("camara")
    if camara_server is None:
        return

    replace_tools(camara_server, "camara", ("buscar_proposicao",))

    @camara_server.tool(name="buscar_proposicao")
    async def camara_buscar_proposicao(
        sigla_tipo: str | None = None,
        numero: int | None = None,
        ano: int | None = None,
        keywords: str | None = None,
        id_deputado_autor: int | None = None,
        pagina: int = 1,
    ) -> str:
        """Busca proposições (PL, PEC, MPV…) na Câmara por tipo, número, ano, palavras-chave ou autor; lista compacta com situação e fonte."""
        results = await camara_client.buscar_proposicoes(
            sigla_tipo=sigla_tipo, numero=numero, ano=ano, keywords=keywords,
            id_deputado_autor=id_deputado_autor, pagina=pagina,
        )
        if not results:
            return "Nenhuma proposição encontrada na Câmara para esses filtros."
        lines = [f"**Câmara — {len(results)} proposição(ões) legislativas**"]
        for item in results[:5]:
            ident = f"{item.sigla_tipo or '—'} {item.numero or '—'}/{item.ano or '—'}"
            lines.extend(("", f"**{ident}**", item.ementa or "Ementa não informada"))
            if item.situacao:
                lines.append(f"Situação: {item.situacao}")
            if item.data_apresentacao:
                lines.append(f"Apresentação: {item.data_apresentacao}")
            if item.uri or item.url_inteiro_teor:
                lines.append(f"Fonte: {item.uri or item.url_inteiro_teor}")
        return "\n".join(lines)
