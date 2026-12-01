"""Formato comum das respostas dos overrides do Hermes.

Regras (valem para todas as ferramentas locais):
- texto pt-BR curto, começando pelo dado pedido;
- listas em bullets com no máximo `MAX_ITENS` itens, sem tabelas largas;
- rodapé com o argumento exato para a próxima página quando houver mais;
- última linha "Fonte: <url primária>";
- datas dd/mm/aaaa ou mês/ano ("jan/2025"); valores "R$ 1.234,56".
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

MAX_ITENS = 10

MESES = ("jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez")

# Órgão e página oficial por prefixo de ferramenta. Usado quando a fonte
# falha, para que o aviso sempre traga um caminho verificável. Somente URLs
# já usadas pelos adapters ou documentadas no TOOLS.md.
FONTES: dict[str, tuple[str, str | None]] = {
    "saude": ("CNES/Ministério da Saúde", "https://apidadosabertos.saude.gov.br/"),
    "opendatasus": ("OpenDataSUS", "https://dadosabertos.saude.gov.br/"),
    "imunizacao": ("Ministério da Saúde (PNI)", "https://dadosabertos.saude.gov.br/"),
    "farmacia_popular": ("Ministério da Saúde (Farmácia Popular)", "https://www.gov.br/saude/pt-br/composicao/sectics/farmacia-popular/publicacoes/farmacias-participante-do-programa-farmacia-popular/view"),
    "bps": ("Banco de Preços em Saúde", "https://apidadosabertos.saude.gov.br/"),
    "ibge": ("IBGE", "https://sidra.ibge.gov.br/"),
    "senado": ("Senado Federal", "https://legis.senado.leg.br/dadosabertos/"),
    "camara": ("Câmara dos Deputados", "https://dadosabertos.camara.leg.br/"),
    "pix": ("Banco Central do Brasil", "https://olinda.bcb.gov.br/olinda/servico/Pix_DadosAbertos/versao/v1/odata/"),
    "tse": ("TSE", "https://dadosabertos.tse.jus.br/"),
    "tse_votacao": ("TSE", "https://dadosabertos.tse.jus.br/"),
    "transparencia": ("Portal da Transparência", "https://api.portaldatransparencia.gov.br/"),
    "jurisprudencia": ("Tribunais superiores", None),
    "jurisprudencia_buscar_jurisprudencia_stj": ("STJ (SCON)", "https://scon.stj.jus.br/SCON/"),
    "jurisprudencia_buscar_jurisprudencia_tst": ("TST", "https://jurisprudencia.tst.jus.br/"),
    "datajud": ("DataJud — CNJ", "https://datajud-wiki.cnj.jus.br/api-publica/"),
    "anvisa": ("ANVISA", "https://dados.anvisa.gov.br/dados/"),
    "inpe": ("INPE", "https://terrabrasilis.dpi.inpe.br/acesso-aos-dados/"),
    "defesa_civil": ("Defesa Civil (S2ID)", "https://dados.gov.br/dados/conjuntos-dados/1aabd419-5677-4fa2-a0e3-a1a3e1a42234"),
    "sinesp": ("Ministério da Justiça e Segurança Pública", "https://dados.gov.br/dados/conjuntos-dados/"),
    "dados_gov_br": ("Portal de Dados Abertos", "https://dados.gov.br/"),
    "anp_precos": ("ANP", "https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis"),
    "atlas_violencia": ("IPEA — Atlas da Violência", None),
    "fnde": ("FNDE", None),
}


def fonte_do_tool(nome: str) -> tuple[str, str | None]:
    """Órgão e URL oficial a partir do nome público da ferramenta."""
    melhor = ""
    for prefixo in FONTES:
        if (nome == prefixo or nome.startswith(prefixo + "_")) and len(prefixo) > len(melhor):
            melhor = prefixo
    if melhor:
        return FONTES[melhor]
    return ("a fonte oficial", None)


def fonte(url: str | None, rotulo: str | None = None) -> str:
    if not url:
        return "Fonte: link direto não retornado pela consulta."
    return f"Fonte: [{rotulo}]({url})" if rotulo else f"Fonte: {url}"


def celula(value: object) -> str:
    """Texto de uma linha, seguro para bullets e tabelas Markdown."""
    return str(value if value not in (None, "") else "—").replace("|", "\\|").replace("\n", " ").strip()


def brl(value: object) -> str:
    if value in (None, ""):
        return "—"
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return celula(value)
    return "R$ " + f"{number:,.2f}".replace(",", "\0").replace(".", ",").replace("\0", ".")


def inteiro(value: object) -> str:
    if value in (None, ""):
        return "—"
    try:
        return f"{int(Decimal(str(value))):,}".replace(",", ".")
    except (InvalidOperation, ValueError):
        return celula(value)


def mes_ano(valor: object) -> str:
    """'202501' ou '2025-01' -> 'jan/2025'."""
    texto = str(valor or "").replace("-", "")
    if len(texto) == 6 and texto.isdigit() and 1 <= int(texto[4:]) <= 12:
        return f"{MESES[int(texto[4:]) - 1]}/{texto[:4]}"
    return celula(valor)


def rodape(exibidos: int, total: int | None = None, proximo: str | None = None) -> str:
    """Linha de paginação com o argumento exato para continuar."""
    if total is not None and total <= exibidos:
        return ""
    base = f"Exibindo {exibidos} de {total}." if total is not None else f"Exibindo {exibidos} resultado(s)."
    return f"{base} Próxima página: {proximo}." if proximo else base


def limitar(valor: int, minimo: int = 1, maximo: int = MAX_ITENS) -> int:
    return min(max(int(valor), minimo), maximo)
