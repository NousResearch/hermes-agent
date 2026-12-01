# MCP Brasil no Hermes

Esta pasta adapta o [MCP Brasil](https://github.com/Mcp-Brasil/mcp-brasil) para o TARS. O serviço `mcp-brasil` do `docker-compose.windows.yml` constrói a imagem upstream fixada num commit e monta esta pasta inteira em `/app/hermes` (somente leitura). O entrypoint é `bootstrap.py`.

## Versão fixada

| Item | Valor |
|---|---|
| Upstream | `Mcp-Brasil/mcp-brasil` @ `2efb258370b125bbf190884283ae10f209b9d335` (v0.14.0) |
| Imagem local | `mcp-brasil:2efb2583` |
| Runtime da imagem | Python 3.13, FastMCP 3.2.3, `mcp` 1.26.0 |
| Transporte | streamable HTTP, porta `8061`, caminho `/mcp` |

### Atualizar o upstream

1. Troque o commit em `build.context` e a tag `image` no compose.
2. Reconstrua: `docker compose -f docker-compose.windows.yml build mcp-brasil`.
3. Rode os testes (abaixo). Um override cuja ferramenta sumiu do upstream gera aviso no log (`não existe no upstream; override registrado como nova`), e o teste de catálogo falha se um override não for publicado.
4. Para cada override da tabela, confira se o upstream já corrigiu o problema. Se corrigiu, apague o override.
5. Gere o catálogo de novo (veja “Catálogo”).

## Estrutura

| Arquivo | Papel |
|---|---|
| `bootstrap.py` | Entrypoint. Instala os módulos na ordem `endpoints` → domínios → `_nomes` → `_guard` e sobe o servidor HTTP sem sessão (`stateless_http`; `MCP_BRASIL_STATELESS=0` volta ao modo com sessão). |
| `_compat.py` | Único ponto de acesso às features upstream (`registry.get_feature`), registro de overrides (`OVERRIDDEN`) e a exceção `ParametroInvalido`. |
| `_guard.py` | Políticas transversais: middleware (tempo limite, erros, corte de resposta), transform de catálogo (descrições de parâmetros e anotações) e roteamento do `executar_lote` pelo servidor. |
| `_nomes.py` | Encurta as ferramentas cujo nome no Hermes (`mcp__mcp_brasil__` + nome) passaria de 64 caracteres; sem isso o cliente acrescenta um sufixo hash e o nome some da documentação. |
| `_http.py` | HTTP síncrono com User-Agent, timeout, retentativa em 429/5xx, limite de tamanho e download atômico. |
| `_background.py` | Download de bases grandes em segundo plano (`preparar`). |
| `_format.py` | Formatação compartilhada: moeda, inteiros, mês/ano, rodapé de paginação, linha de fonte e o mapa `FONTES` (órgão e URL por prefixo). |
| `_geo.py` | UF ↔ código IBGE, normalização de nomes e cache da lista de municípios do IBGE. |
| demais `*.py` | Um módulo por domínio, cada um com `install(mcp)`. |
| `tests/` | Testes sem rede. |

### Como adicionar ou mudar um override

1. Num módulo de domínio, obtenha o servidor da feature com `feature_server("<prefixo>")` e saia se for `None` (feature desligada por falta de credencial não pode derrubar o startup).
2. Chame `replace_tools(server, "<prefixo>", ("<nome>", ...))` antes de registrar as versões novas com `@server.tool(name=...)`.
3. Declare parâmetros com `Annotated[..., Field(description=...)]`. Docstrings no estilo `Args:` também viram descrição, mas o `Field` é mais claro.
4. Argumento inválido do modelo: `raise ParametroInvalido("...")`. Falha da fonte externa: deixe a exceção subir; o middleware transforma em aviso.
5. Faça I/O de rede com `_http` (ou `aget_*` em ferramentas async). Não use `urlopen` direto.
6. Termine a resposta com `fonte(url)` e, se paginar, com `rodape(...)`.
7. Registre o módulo em `MODULES` no `bootstrap.py`.

## Políticas do `_guard`

O cliente Hermes abre o circuito do servidor inteiro depois de 3 erros seguidos (60 s de pausa). Por isso o middleware separa erro do modelo de falha da fonte:

| Situação | Resposta | `isError` |
|---|---|---|
| Argumento fora do schema ou `ParametroInvalido` | `Parâmetro inválido: …` | sim |
| Fonte externa falhou (rede, HTTP, JSON, tempo esgotado) | `Fonte indisponível: <órgão> (…). Isso não indica ausência de dados. Consulte: <url>` | não |
| Base grande sendo baixada | `A base oficial … está sendo baixada em segundo plano…` | não |
| Resposta acima do limite | corte em fim de linha, mantendo a linha `Fonte:` e a nota `[Resposta reduzida …]` | não |

| Variável | Padrão | Efeito |
|---|---|---|
| `MCP_BRASIL_TOOL_TIMEOUT` | `100` | segundos por chamada (abaixo dos 120 s do cliente Hermes) |
| `MCP_BRASIL_MAX_RESPONSE_CHARS` | `14000` | tamanho máximo do texto (o Hermes corta em 16000) |
| `MCP_BRASIL_HTTP_TIMEOUT` / `MCP_BRASIL_HTTP_MAX_RETRIES` | `25` / `1` | também usados por `_http` |
| `MCP_BRASIL_DATASET_CACHE_DIR` | `/var/lib/mcp-brasil/datasets` | cache das bases baixadas (S2ID, ANVISA, TSE) |
| `MCP_BRASIL_PORT` | `8061` | porta do servidor |

O transform de catálogo também marca todas as ferramentas com `readOnlyHint`, `idempotentHint` e `openWorldHint`; as `refrescar_*` recebem `readOnlyHint: false`.

## Overrides

Ferramentas substituídas (65 na configuração atual, listadas em `_compat.OVERRIDDEN`):

| Módulo | Motivo | Ferramentas |
|---|---|---|
| `endpoints` | rotas e contratos aposentados no upstream (ANAC VRA, Atlas da Violência, TCE-CE, TCU); não troca ferramentas | — |
| `saude` | código IBGE de 7 dígitos → CNES de 6, tipos de urgência 42/73/76, paginação | `saude_buscar_estabelecimentos`, `saude_buscar_urgencias`, `saude_resumo_rede_municipal` |
| `farmacia_popular` | lista oficial de participantes em vez de tipo CNES | `farmacia_popular_buscar_farmacias`, `farmacia_popular_farmacia_mais_proxima` |
| `b3` | cotações via brapi.dev | `b3_blue_chips` |
| `ibge` | período e link SIDRA legível; parâmetro `municipio` (código de 7 dígitos) | `ibge_consultar_agregado` |
| `legislativo` | parsers atuais da Câmara e do Senado | `camara_buscar_proposicao`, `senado_buscar_materia`, `senado_detalhe_materia` |
| `tse` | resultados pelo CDN oficial; candidaturas pelos arquivos abertos | as 15 `tse_*` |
| `transparencia` | rotas e parâmetros do OpenAPI oficial | 5 ferramentas de despesas, servidores, viagens e documentos |
| `anp_precos` | respostas compactas com período efetivo | 6 `anp_precos_*` |
| `compras_bps` | CATMAT e Banco de Preços em Saúde | 3 `bps_*`, `compras_dadosabertos_buscar_material_catmat` |
| `tse_votacao` | turno explícito e agregação nacional | `tse_votacao_top_votados_cargo` |
| `jurisprudencia` | STJ (SCON) e TST com cartões compactos | `..._stj`, `..._tst` |
| `anvisa` | CSV oficial de medicamentos em cache | as 10 `anvisa_*` |
| `inpe` | CSVs do Queimadas e WFS do TerraBrasilis | as 4 `inpe_*` |
| `pf_prf` | páginas atuais da PF/PRF e ajustes no Dados.gov.br | 6 `sinesp_*`, 2 `dados_gov_br_*` |

Ferramentas novas, sem equivalente upstream: `pix_transacoes_por_municipio`, `pix_estatisticas_nacionais`, `pix_contestacoes_fraudes_med`, `defesa_civil_consultar_desastres_s2id`, `senado_despesas_senador`, `senado_perfil_senador_completo`, `senado_consultar_materia`, `camara_perfil_deputado_completo`, `camara_consultar_gastos`.

Renomeadas por `_nomes` (nome antigo → novo): `compras_contratosgovbr_consultar_{empenhos,faturas,historico,terceirizados}_contrato` → `compras_contratosgovbr_{…}_contrato`, `transparencia_consultar_coronavirus_transferencias` → `transparencia_coronavirus_transferencias`, `transparencia_buscar_empresas_beneficios_fiscais` → `transparencia_empresas_beneficios_fiscais`, `anac_pontualidade_pontualidade_aeroporto_partida` → `anac_pontualidade_aeroporto_partida`, `anuncios_eleitorais_buscar_anuncios_por_financiador` → `anuncios_eleitorais_anuncios_por_financiador`, `anuncios_eleitorais_analisar_demografia_anuncios` → `anuncios_eleitorais_demografia_anuncios`.

Correções genéricas que valem a pena propor upstream: Senado `/processo` (`legislativo.py`), Atlas CMS, TCE-CE, defaults do TCU e ANAC VRA (`endpoints.py`).

## Testes

Sem rede, dentro da imagem do serviço:

```sh
docker run --rm -v ./docker/mcp-brasil:/app/hermes:ro --entrypoint sh mcp-brasil:2efb2583 \
  -c "uv pip install -q pytest && /app/.venv/bin/python -m pytest -q -p no:cacheprovider /app/hermes/tests"
```

Cobrem: publicação dos overrides e catálogo sem `Args:`, roteamento do `executar_lote`, cada caminho do middleware e os helpers puros.

Depois de subir o serviço, valide ao vivo pelo Hermes (`hermes mcp test mcp-brasil`) e registre o resultado em `docs/mcp-brasil/VALIDACAO.md`.

## Catálogo

`docs/mcp-brasil/CATALOGO.md` é gerado; não edite à mão:

```sh
docker compose -f docker-compose.windows.yml run --rm --no-deps \
  -v ./scripts:/app/scripts:ro --entrypoint /app/.venv/bin/python \
  mcp-brasil /app/scripts/mcp_brasil_catalog.py > docs/mcp-brasil/CATALOGO.md
```

Com `--aliases /caminho/config.yaml` (monte o arquivo no container), o catálogo ganha uma seção que aponta divergências entre os `search_aliases` do Hermes e as features reais.
