# Catálogo MCP Brasil

> Gerado em 2026-12-01 por `scripts/mcp_brasil_catalog.py` a partir do `tools/list` do serviço com os overrides do Hermes. **Não edite à mão**: rode o script de novo.

549 ferramentas em 71 features. ✱ marca ferramenta substituída por override local (`docker/mcp-brasil/`); ✎ marca ferramenta que altera estado local (ex.: refrescar cache). O schema vivo (`tool_describe`) continua sendo a autoridade.

Features não carregadas neste ambiente (credencial ausente): `anuncios_eleitorais`.

## `ana` — 3 ferramenta(s)

ANA — Agência Nacional de Águas: estações hidrológicas, telemetria fluviométrica e monitoramento de reservatórios.

- **`ana_buscar_estacoes`** — Busca estações hidrológicas da ANA no sistema Hidroweb. Permite pesquisar estações fluviométricas e pluviométricas por código, nome, rio, bacia ou sub-bacia hidrográfica.
  - `codigo_bacia` (string; opcional) · Código da bacia hidrográfica.
  - `codigo_estacao` (string; opcional) · Código da estação (ex: "60435000").
  - `codigo_rio` (string; opcional) · Código do rio para filtrar.
  - `codigo_sub_bacia` (string; opcional) · Código da sub-bacia.
  - `nome_estacao` (string; opcional) · Nome da estação (busca parcial).
  - `tipo_estacao` (integer; opcional) · Tipo da estação (1=Fluviométrica, 2=Pluviométrica).
- **`ana_consultar_telemetria`** — Consulta dados telemétricos de uma estação hidrológica da ANA. Retorna leituras de nível da água, vazão e precipitação (chuva) de uma estação. Os dados são coletados automaticamente por sensores em tempo real.
  - `codigo_estacao` (string; obrigatório) · Código da estação (ex: "60435000").
  - `data_fim` (string; opcional) · Data final no formato dd/MM/yyyy (opcional).
  - `data_inicio` (string; opcional) · Data inicial no formato dd/MM/yyyy (opcional).
- **`ana_monitorar_reservatorios`** — Monitora reservatórios do Sistema de Acompanhamento de Reservatórios (SAR) da ANA. Retorna dados de volume útil, cota, vazão afluente e defluente dos principais reservatórios brasileiros. Útil para acompanhar a situação hídrica e o nível dos reservatórios de hidrelétricas.
  - `codigo_reservatorio` (string; opcional) · Código do reservatório (opcional).
  - `data_fim` (string; opcional) · Data final no formato dd/MM/yyyy (opcional).
  - `data_inicio` (string; opcional) · Data inicial no formato dd/MM/yyyy (opcional).

## `anac_pontualidade` — 5 ferramenta(s)

ANAC Pontualidade — % atrasos/cancelamentos mensais (Res. 218) com consulta SQL via DuckDB. Opt-in: MCP_BRASIL_DATASETS=anac_pontualidade.

- **`anac_pontualidade_consultar_voo_pontualidade`** — Pontualidade de um voo específico (empresa + número) em todas as rotas.
  - `empresa_prefix` (string; obrigatório) · Código ICAO ou parte do nome da empresa (ex: "GLO", "LATAM", "AZUL").
  - `numero_voo` (string; obrigatório) · Número do voo (ex: "0963").
- **`anac_pontualidade_info_anac_pontualidade`** — Estado do cache local do dataset ANAC Pontualidade.
  - sem parâmetros
- **`anac_pontualidade_pontualidade_aeroporto_partida`** — Pontualidade das partidas de um aeroporto, agregada por destino.
  - `icao_aerodromo` (string; obrigatório) · ICAO do aeroporto de origem (ex: SBGR, SBGL, SBBR).
  - `top` (integer; opcional) · padrão `20` · Máx destinos (padrão 20).
- **`anac_pontualidade_ranking_empresas_atraso`** — Ranking de empresas com maior % médio de atrasos (>30min).
  - `top` (integer; opcional) · padrão `20` · Quantidade (padrão 20, máximo 50).
- **`anac_pontualidade_rotas_mais_atrasadas`** — Rotas com maior % de atraso >30min.
  - `min_voos` (integer; opcional) · padrão `50` · Mínimo de etapas previstas para incluir a rota (filtra rotas raras).
  - `top` (integer; opcional) · padrão `25` · Quantidade (padrão 25, máximo 100).

## `anac_rab` — 6 ferramenta(s)

ANAC RAB — Registro Aeronáutico Brasileiro (~75k aeronaves) com consulta SQL via DuckDB. Busca por matrícula, operador, fabricante, UF. Opt-in: MCP_BRASIL_DATASETS=anac_rab.

- **`anac_rab_aeronaves_por_operador`** — Lista aeronaves registradas sob um operador (por nome ou CNPJ).
  - `limite` (integer; opcional) · padrão `30` · Máx linhas (padrão 30, máximo 200).
  - `operador` (string; obrigatório) · Nome (ou parte) do operador ou CNPJ (só dígitos).
- **`anac_rab_aeronaves_por_uf`** — Distribuição de aeronaves por UF do operador. Extrai a UF do campo composto `operadores` (formato `NOME|CNPJ|UF`).
  - sem parâmetros
- **`anac_rab_consultar_aeronave`** — Consulta uma aeronave pelo prefixo/matrícula (ex: PR-ABC, PT-XYZ).
  - `matricula` (string; obrigatório) · Matrícula brasileira (com ou sem hífen, case-insensitive).
- **`anac_rab_info_anac_rab`** — Estado do cache local do dataset ANAC RAB.
  - sem parâmetros
- **`anac_rab_top_fabricantes`** — Ranking de fabricantes com mais aeronaves ativas no Brasil.
  - `top` (integer; opcional) · padrão `20` · Quantidade (padrão 20, máximo 50).
- **`anac_rab_valores_distintos_rab`** — Valores distintos de uma coluna do dataset RAB.
  - `coluna` (string; obrigatório) · Uma de: tp_motor, tp_operacao, ds_categoria_homologacao, cd_interdicao, cd_cls, tp_pouso, cf_operacional.
  - `top` (integer; opcional) · padrão `30` · Máx (padrão 30).

## `anac_tarifas` — 6 ferramenta(s)

ANAC Tarifas — ~4,3M linhas/ano de bilhetes vendidos, com consulta SQL via DuckDB. Preço médio por rota, série histórica, comparativo entre companhias. Popular cache com scripts/refresh_anac_tarifas.py. Opt-in: MCP_BRASIL_DATASETS=anac_tarifas.

- **`anac_tarifas_evolucao_preco_empresa`** — Evolução mensal do preço médio de uma companhia.
  - `ano` (integer; opcional) · Ano (opcional).
  - `empresa` (string; obrigatório) · ICAO da empresa (ex: GLO=Gol, TAM/LAN=Latam, AZU=Azul).
- **`anac_tarifas_info_anac_tarifas`** — Estado do cache local do dataset ANAC Tarifas. Retorna métricas (linhas, tamanho, frescor). Se o cache não existir, sugere rodar scripts/refresh_anac_tarifas.py.
  - sem parâmetros
- **`anac_tarifas_preco_medio_rota`** — Preço médio praticado numa rota (origem ICAO → destino ICAO).
  - `ano` (integer; opcional) · Ano (opcional — se omitido agrega todos os anos em cache).
  - `destino` (string; obrigatório) · ICAO do aeroporto destino (ex: SBRF, SBBR).
  - `origem` (string; obrigatório) · ICAO do aeroporto origem (ex: SBGR, SBGL).
- **`anac_tarifas_preco_por_empresa`** — Preço médio por companhia numa rota — comparativo concorrencial.
  - `ano` (integer; opcional) · Ano (opcional).
  - `destino` (string; obrigatório) · ICAO destino.
  - `origem` (string; obrigatório) · ICAO origem.
- **`anac_tarifas_top_rotas_caras`** — Rotas com maior preço médio de bilhete.
  - `ano` (integer; opcional) · padrão `2024` · Ano (default 2024).
  - `min_bilhetes` (integer; opcional) · padrão `1000` · Mínimo de bilhetes vendidos pra entrar no ranking.
  - `top` (integer; opcional) · padrão `20` · Quantidade (padrão 20, máx 100).
- **`anac_tarifas_valores_distintos_tarifas`** — Valores distintos (empresa, origem, destino).
  - `coluna` (string; obrigatório) · Uma de: empresa, origem, destino, ano.
  - `top` (integer; opcional) · padrão `20` · Máx (padrão 20).

## `anac_vra` — 6 ferramenta(s)

ANAC VRA — Voo Regular Ativo mensal (2024) com consulta SQL via DuckDB. ~12 CSVs agregados. Opt-in: MCP_BRASIL_DATASETS=anac_vra.

- **`anac_vra_info_anac_vra`** — Estado do cache local do dataset ANAC VRA.
  - sem parâmetros
- **`anac_vra_pontualidade_aeroporto`** — Análise de pontualidade dos voos de um aeroporto. Conta voos com situação REALIZADO, CANCELADO ou outras.
  - `icao_aerodromo` (string; obrigatório) · Código ICAO do aeroporto (ex: SBGR, SBKP, SBGL).
  - `limite` (integer; opcional) · padrão `30` · Máx situações (padrão 30).
- **`anac_vra_ranking_empresas`** — Ranking de companhias por volume de voos.
  - `top` (integer; opcional) · padrão `20` · Quantidade (padrão 20, máximo 50).
- **`anac_vra_top_justificativas`** — Principais códigos de justificativa para atrasos/cancelamentos.
  - `top` (integer; opcional) · padrão `15` · Quantidade (padrão 15, máximo 50).
- **`anac_vra_top_rotas`** — Rotas mais operadas (origem→destino).
  - `top` (integer; opcional) · padrão `20` · Quantidade (padrão 20, máximo 100).
- **`anac_vra_voos_empresa`** — Lista voos operados por uma companhia (pelo ICAO da empresa).
  - `icao_empresa` (string; obrigatório) · Código ICAO da companhia (ex: GLO=GOL, TAM=LATAM, AZU=Azul, VRG=Gol antigo, PTB=Passaredo).
  - `limite` (integer; opcional) · padrão `50` · Máx linhas (padrão 50, máximo 500).

## `aneel` — 4 ferramenta(s)

ANEEL — setor elétrico: geração (SIGA), mini/micro geração distribuída, tarifas, bandeiras, autos de infração

- **`aneel_buscar_datasets_aneel`** — Busca datasets ANEEL por palavra-chave (full-text sobre títulos/descrições).
  - `limite` (integer; opcional) · padrão `20` · Máximo (padrão 20, máx 100).
  - `termo` (string; obrigatório) · Palavra-chave (ex: 'solar', 'tarifa', 'reclamação').
- **`aneel_datasets_chave_aneel`** — Lista curada dos datasets ANEEL mais importantes (offline).
  - sem parâmetros
- **`aneel_detalhe_dataset_aneel`** — Detalhe completo de um dataset ANEEL, com URLs dos recursos para download.
  - `package_id` (string; obrigatório) · Nome do package (ex: 'siga-sistema-de-informacoes-de-geracao-da-aneel').
- **`aneel_listar_datasets_aneel`** — Lista os datasets publicados no portal ANEEL.
  - `filtro` (string; opcional) · Substring a filtrar pelos nomes de packages.
  - `limite` (integer; opcional) · padrão `50` · Máximo exibido (padrão 50, máx 500).

## `anp_precos` — 7 ferramenta(s)

ANP — preços semanais de combustíveis por posto/município/bandeira (cobertura 2024). Consulta SQL via DuckDB local. Opt-in: MCP_BRASIL_DATASETS=anp_precos.

- **`anp_precos_info_anp_precos`** ✱ — Mostra cache, período efetivo das coletas e fonte oficial da ANP.
  - sem parâmetros
- **`anp_precos_media_preco_por_bandeira`** ✱ — Compara médias por bandeira; sem ano/mês usa as quatro semanas mais recentes.
  - `ano` (integer; opcional)
  - `limite` (integer; opcional) · padrão `8`
  - `mes` (integer; opcional)
  - `produto` (string; obrigatório)
  - `uf` (string; obrigatório)
- **`anp_precos_media_preco_uf`** ✱ — Resume preço médio, mínimo e máximo na janela recente ou período histórico.
  - `ano` (integer; opcional)
  - `mes` (integer; opcional)
  - `produto` (string; obrigatório)
  - `uf` (string; obrigatório)
- **`anp_precos_precos_por_municipio`** ✱ — Lista preços por município, produto e período; datas em DD/MM/AAAA.
  - `ano` (integer; opcional)
  - `limite` (integer; opcional) · padrão `10`
  - `mes` (integer; opcional)
  - `municipio` (string; obrigatório)
  - `produto` (string; opcional)
  - `uf` (string; obrigatório)
- **`anp_precos_refrescar_anp_precos`** ✱ ✎ — Atualiza o histórico ANP e os arquivos das quatro semanas recentes.
  - sem parâmetros
- **`anp_precos_top_postos_caros`** ✱ — Lista os maiores preços observados, com período explícito e limite compacto.
  - `ano` (integer; opcional)
  - `limite` (integer; opcional) · padrão `8`
  - `mes` (integer; opcional)
  - `produto` (string; obrigatório)
  - `uf` (string; obrigatório)
- **`anp_precos_valores_distintos_anp`** — Lista os valores distintos de uma coluna categórica da base ANP.
  - `coluna` (string; obrigatório) · Nome da coluna (produto, bandeira, estado, regiao, unidade).
  - `limite` (integer; opcional) · padrão `100` · Número máximo de valores (padrão 100).

## `antt` — 4 ferramenta(s)

ANTT — rodovias concedidas, acidentes, transporte de cargas e passageiros, pedágios

- **`antt_buscar_datasets_antt`** — Busca datasets ANTT por palavra-chave.
  - `limite` (integer; opcional) · padrão `20` · Máximo (padrão 20, máx 100).
  - `termo` (string; obrigatório) · Palavra-chave (ex: 'acidente', 'pedágio', 'carga').
- **`antt_datasets_chave_antt`** — Datasets ANTT mais usados (curadoria, offline).
  - sem parâmetros
- **`antt_detalhe_dataset_antt`** — Detalhe de um dataset ANTT com URLs dos recursos para download.
  - `package_id` (string; obrigatório) · Nome do package (ex: 'acidentes-rodovias').
- **`antt_listar_datasets_antt`** — Lista datasets do portal ANTT.
  - `filtro` (string; opcional) · Substring para filtrar por nome.
  - `limite` (integer; opcional) · padrão `50` · Máximo (padrão 50, máx 500).

## `anvisa` — 10 ferramenta(s)

ANVISA: busca de medicamentos no Bulário Eletrônico, consulta de bulas, categorias (genérico, similar, referência), princípios ativos, preços CMED e registros de medicamentos.

- **`anvisa_buscar_genericos`** ✱ — Busca medicamentos da categoria Genérico pelo nome ou princípio ativo.
  - `nome` (string; obrigatório)
  - `pagina` (integer; opcional) · padrão `1`
- **`anvisa_buscar_medicamento`** ✱ — Busca medicamentos pelo nome na base oficial aberta da ANVISA.
  - `nome` (string; obrigatório)
  - `pagina` (integer; opcional) · padrão `1`
- **`anvisa_buscar_por_categoria`** ✱ — Busca medicamentos por categoria, opcionalmente combinada com o nome.
  - `categoria` (string; obrigatório)
  - `nome` (string; opcional)
  - `pagina` (integer; opcional) · padrão `1`
- **`anvisa_buscar_por_empresa`** ✱ — Busca diretamente pela empresa detentora do registro ANVISA.
  - `empresa` (string; obrigatório)
  - `pagina` (integer; opcional) · padrão `1`
- **`anvisa_buscar_por_principio_ativo`** ✱ — Busca registros de medicamentos por princípio ativo na base da ANVISA.
  - `pagina` (integer; opcional) · padrão `1`
  - `principio_ativo` (string; obrigatório)
- **`anvisa_consultar_bula`** ✱ — Informa a página oficial de bulas; a base aberta de registro não contém PDFs.
  - `numero_processo` (string; obrigatório)
- **`anvisa_informacoes_bula`** ✱ — Informa onde consultar bulas aprovadas pela ANVISA.
  - sem parâmetros
- **`anvisa_listar_categorias`** ✱ — Lista as categorias regulatórias encontradas no cadastro aberto de medicamentos.
  - sem parâmetros
- **`anvisa_resumo_regulatorio`** ✱ — Resume cadastro, categoria, empresa e situação do registro ANVISA.
  - `nome` (string; obrigatório)
- **`anvisa_verificar_registro`** ✱ — Verifica a situação cadastral do medicamento nos registros abertos da ANVISA.
  - `nome` (string; obrigatório)

## `atlas_violencia` — 7 ferramenta(s)

Atlas da Violência (IPEA/FBSP): séries históricas de homicídios, violência por gênero/raça, suicídios, armas de fogo, mortes no trânsito e intervenção policial por município, UF e região.

- **`atlas_violencia_consultar_serie_violencia`** — Consulta metadados de uma série específica do Atlas. Retorna o nome/título da série. Útil para confirmar o que uma série representa antes de consultar seus valores.
  - `serie_id` (integer; obrigatório) · ID da série.
- **`atlas_violencia_consultar_valores_por_regiao`** — Consulta valores de uma série filtrados por regiões específicas. Ideal para comparar estados ou municípios específicos. Para municípios, use abrangencia=4 e códigos IBGE (ex: "3304557" para Rio de Janeiro, "3550308" para São Paulo).
  - `abrangencia` (integer; opcional) · padrão `3` · Escopo: 1=País, 2=Região, 3=UF, 4=Município.
  - `regioes` (string; obrigatório) · Códigos separados por vírgula (ex: "33,35" para RJ e SP).
  - `serie_id` (integer; obrigatório) · ID da série (obtido via listar_series_tema).
- **`atlas_violencia_consultar_valores_violencia`** — Consulta valores de uma série temporal do Atlas da Violência. Retorna os dados (contagens, taxas) da série para a abrangência geográfica escolhida. Para séries de homicídio, retorna valores por ano para cada UF, região ou município.
  - `abrangencia` (integer; opcional) · padrão `3` · Escopo geográfico: 1=País, 2=Região, 3=UF, 4=Município.
  - `serie_id` (integer; obrigatório) · ID da série (obtido via listar_series_tema).
- **`atlas_violencia_listar_fontes_violencia`** — Lista as fontes de dados do Atlas da Violência. Retorna as fontes primárias (SIM/DataSUS, IBGE, etc.) de onde os dados do Atlas são extraídos.
  - sem parâmetros
- **`atlas_violencia_listar_metadados_violencia`** — Lista unidades de medida e periodicidades do Atlas da Violência. Retorna as unidades (taxa por 100mil, quantidade, proporção) e periodicidades (anual, mensal, etc.) disponíveis nas séries.
  - sem parâmetros
- **`atlas_violencia_listar_series_tema`** — Lista as séries de dados disponíveis para um tema do Atlas. Cada tema contém múltiplas séries (ex: "Homicídios" tem séries para total, por sexo, por raça, taxa por 100mil, etc.). Use o ID da série para consultar os valores com consultar_valores_violencia.
  - `tema_id` (integer; obrigatório) · ID do tema (obtido via listar_temas_violencia).
- **`atlas_violencia_listar_temas_violencia`** — Lista todos os temas disponíveis no Atlas da Violência. Retorna os temas (grupos temáticos) com seus IDs para uso em consultas de séries e dados. Inclui homicídios, violência por gênero, raça, armas de fogo, trânsito e mais.
  - sem parâmetros

## `b3` — 6 ferramenta(s)

B3/bolsa brasileira — cotações real-time de ações, FIIs, BDRs, criptomoedas via brapi.dev

- **`b3_blue_chips`** ✱ — Cotações de blue chips; sem BRAPI_TOKEN, retorna apenas os quatro tickers de teste da brapi.dev.
  - sem parâmetros
- **`b3_cotacao_ativo`** — Cotação real-time de uma ação/FII/BDR na B3.
  - `ticker` (string; obrigatório) · Símbolo (ex: 'PETR4', 'VALE3', 'MXRF11').
- **`b3_cotacoes_multiplas`** — Cotações de múltiplos ativos em uma tabela. Limite do tier gratuito brapi.dev: **até 3 tickers por chamada** sem token. Para mais que 3, configure ``BRAPI_TOKEN``.
  - `tickers` (string; obrigatório) · Símbolos separados por vírgula (ex: 'PETR4,VALE3,ITUB4').
- **`b3_historico_ativo`** — Histórico de cotações de um ativo.
  - `intervalo` (string; opcional) · padrão `1d` · '1d' (diário), '1wk' (semanal), '1mo' (mensal).
  - `periodo` (string; opcional) · padrão `1mo` · '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', 'max'.
  - `ticker` (string; obrigatório) · Símbolo (ex: 'PETR4').
- **`b3_indices_b3`** — Cotações dos principais índices da B3 (Ibovespa, IFIX, etc.). **Requer BRAPI_TOKEN** (índices são endpoint restrito). Sem token, retorna apenas o catálogo dos índices disponíveis.
  - sem parâmetros
- **`b3_top_ativos_volume`** — Lista ativos da B3 ordenados por volume (desc).
  - `limite` (integer; opcional) · padrão `15` · Top N (padrão 15, máx 100).
  - `tipo` (string; opcional) · padrão `stock` · 'stock' (ações), 'fund' (FIIs), 'bdr'.

## `bacen` — 9 ferramenta(s)

Séries temporais do BCB: juros, inflação, câmbio, PIB, emprego e +190 indicadores

- **`bacen_buscar_serie`** — Busca séries no catálogo do BCB por nome ou descrição. Busca por texto sem acentos (ex: 'inflacao' encontra 'Inflação'). Retorna séries com código, nome, categoria e periodicidade.
  - `termo` (string; obrigatório) · Termo de busca (mínimo 2 caracteres).
- **`bacen_calcular_variacao`** — Calcula a variação percentual de uma série do BCB entre datas ou períodos. Mostra variação absoluta e percentual, além de estatísticas (máximo, mínimo, média, amplitude). Útil para análise de tendências.
  - `codigo` (integer; obrigatório) · Código da série no SGS/BCB.
  - `data_final` (string; opcional) · Data final (yyyy-MM-dd ou dd/MM/yyyy).
  - `data_inicial` (string; opcional) · Data inicial (yyyy-MM-dd ou dd/MM/yyyy).
  - `periodos` (integer; opcional) · Alternativa: usar os últimos N períodos (ignora datas).
- **`bacen_comparar_series`** — Compara 2 a 5 séries temporais do BCB no mesmo período. Calcula variação, máximo, mínimo e média de cada série, e ordena por variação percentual. Útil para análise comparativa.
  - `codigos` (lista de integer; obrigatório) · Lista de 2 a 5 códigos de séries para comparar.
  - `data_final` (string; obrigatório) · Data final (yyyy-MM-dd ou dd/MM/yyyy).
  - `data_inicial` (string; obrigatório) · Data inicial (yyyy-MM-dd ou dd/MM/yyyy).
- **`bacen_consultar_serie`** — Consulta valores de uma série temporal do Banco Central por código. Retorna dados históricos com data e valor de qualquer série do SGS (Sistema Gerenciador de Séries Temporais). O catálogo tem 190+ séries populares. Use buscar_serie() para encontrar códigos.
  - `codigo` (integer; obrigatório) · Código da série no SGS/BCB (ex: 433 para IPCA, 432 para Selic).
  - `data_final` (string; opcional) · Data final yyyy-MM-dd ou dd/MM/yyyy (opcional).
  - `data_inicial` (string; opcional) · Data inicial yyyy-MM-dd ou dd/MM/yyyy (opcional).
- **`bacen_expectativas_focus`** — Consulta expectativas do mercado do Boletim Focus do BCB. O Boletim Focus é publicado semanalmente pelo Banco Central com as projeções do mercado para os principais indicadores econômicos. Indicadores disponíveis: IPCA, IGP-M, Selic, Câmbio, PIB.
  - `data_inicio` (string; opcional) · Data mínima das expectativas (YYYY-MM-DD). Opcional.
  - `indicador` (string; opcional) · padrão `IPCA` · Indicador econômico (IPCA, IGP-M, Selic, Câmbio, PIB). Padrão: IPCA.
  - `limite` (integer; opcional) · padrão `10` · Número máximo de registros (padrão 10).
- **`bacen_indicadores_atuais`** — Obtém os valores mais recentes dos principais indicadores econômicos. Consulta em paralelo: Selic (a.a.), IPCA mensal, IPCA 12 meses, Dólar PTAX (venda) e IBC-Br. Útil para um panorama rápido da economia.
  - sem parâmetros
- **`bacen_metadados_serie`** — Obtém metadados/informações de uma série do Banco Central. Retorna nome, periodicidade, unidade, fonte e outras informações. Tenta o endpoint de metadados e, se indisponível, usa o catálogo interno.
  - `codigo` (integer; obrigatório) · Código da série no SGS/BCB.
- **`bacen_series_populares`** — Lista as 190+ séries temporais do BCB disponíveis no catálogo. Inclui séries de juros, inflação, câmbio, PIB, emprego, crédito, fiscal, setor externo, agregados monetários, poupança e expectativas. Use o código da série com consultar_serie() ou ultimos_valores().
  - `categoria` (string; opcional) · Filtrar por categoria (ex: Juros, Inflação, Câmbio). Opcional.
- **`bacen_ultimos_valores`** — Obtém os últimos N valores de uma série temporal do BCB. Útil para consultar os dados mais recentes de qualquer indicador. Padrão: últimos 10 valores.
  - `codigo` (integer; obrigatório) · Código da série no SGS/BCB (ex: 433, 432, 3698).
  - `quantidade` (integer; opcional) · padrão `10` · Quantidade de valores (1 a 1000, padrão 10).

## `bcb_olinda` — 8 ferramenta(s)

BCB Olinda — PTAX (câmbio oficial), Expectativas Focus (Selic/IPCA/PIB), taxas de juros bancárias

- **`bcb_olinda_focus_anual`** — Expectativas Focus anuais para um indicador.
  - `indicador` (string; obrigatório) · Nome (ex: 'IPCA', 'Selic', 'PIB Total', 'Câmbio').
  - `top` (integer; opcional) · padrão `15` · Número de pontos (padrão 15, máx 100).
- **`bcb_olinda_focus_mensal`** — Expectativas Focus mensais (para IPCA, IGP-M, etc. — horizonte mensal).
  - `indicador` (string; obrigatório) · Nome do indicador.
  - `top` (integer; opcional) · padrão `15` · Máximo de pontos.
- **`bcb_olinda_focus_selic`** — Expectativas Focus para Selic por reunião do Copom (próximas reuniões).
  - sem parâmetros
- **`bcb_olinda_listar_indicadores_focus`** — Catálogo dos indicadores disponíveis na pesquisa Focus.
  - sem parâmetros
- **`bcb_olinda_listar_moedas_ptax`** — Lista todas as moedas com cotação PTAX disponível.
  - sem parâmetros
- **`bcb_olinda_ptax_dolar`** — Cotação PTAX do dólar em uma data específica.
  - `data` (string; obrigatório) · Data no formato MM-DD-YYYY (ex: '04-23-2026').
- **`bcb_olinda_ptax_dolar_periodo`** — Cotações PTAX do dólar em um período.
  - `data_final` (string; obrigatório) · MM-DD-YYYY.
  - `data_inicial` (string; obrigatório) · MM-DD-YYYY.
- **`bcb_olinda_ptax_moeda`** — Cotação PTAX de uma moeda específica.
  - `data` (string; obrigatório) · MM-DD-YYYY.
  - `moeda` (string; obrigatório) · Sigla (ex: 'EUR', 'GBP', 'JPY').

## `bndes` — 4 ferramenta(s)

BNDES dados abertos: operações de financiamento, exportação, desembolsos, instituições credenciadas e datasets via CKAN API.

- **`bndes_buscar_datasets_bndes`** — Busca datasets no portal de dados abertos do BNDES. O BNDES disponibiliza 46 datasets com dados sobre financiamentos, desembolsos, exportações, instituições credenciadas e mais.
  - `limite` (integer; opcional) · padrão `10` · Máximo de resultados (padrão 10).
  - `query` (string; obrigatório) · Termo de busca (ex: 'financiamento', 'exportação', 'desembolso').
- **`bndes_consultar_operacoes_bndes`** — Consulta operações de financiamento do BNDES. Pesquisa no banco com 2.3M+ operações de financiamento (automáticas) ou 23K operações não-automáticas (com descrição de projeto).
  - `busca` (string; opcional) · Busca textual livre em todos os campos. Opcional.
  - `limite` (integer; opcional) · padrão `20` · Máximo de resultados (padrão 20, máximo 100).
  - `nao_automaticas` (boolean; opcional) · padrão `False` · Se True, busca operações não-automáticas (com projeto). Padrão False.
  - `offset` (integer; opcional) · padrão `0` · Deslocamento para paginação. Padrão 0.
  - `porte` (string; opcional) · Porte do cliente (ex: 'MICRO', 'PEQUENA', 'MÉDIA', 'GRANDE'). Opcional.
  - `setor` (string; opcional) · Setor CNAE (ex: 'INDÚSTRIA DE TRANSFORMAÇÃO'). Opcional.
  - `uf` (string; opcional) · Sigla da UF (ex: SP, RJ, MG). Opcional.
- **`bndes_detalhar_dataset_bndes`** — Detalha um dataset do BNDES com seus recursos disponíveis. Mostra metadados e lista de recursos (CSVs, PDFs) com IDs para consulta via datastore_search.
  - `nome` (string; obrigatório) · Nome do dataset (ex: 'operacoes-financiamento', 'desembolsos').
- **`bndes_listar_instituicoes_bndes`** — Lista instituições financeiras credenciadas pelo BNDES. Mostra os bancos e instituições autorizados a operar com recursos do BNDES em operações indiretas de financiamento.
  - sem parâmetros

## `bps` — 3 ferramenta(s)

Banco de Preços em Saúde (BPS): preços de medicamentos e dispositivos médicos comprados pelo governo em todas as esferas.

- **`bps_buscar_catmat_bps`** ✱ — Busca preços BPS pelo código CATMAT, enviando o filtro à API oficial.
  - `codigo_catmat` (string; obrigatório)
  - `limite` (integer; opcional) · padrão `20`
  - `offset` (integer; opcional) · padrão `0`
- **`bps_buscar_medicamento_bps`** ✱ — Busca medicamentos no BPS por descrição resolvida no CATMAT ou por código.
  - `codigo_catmat` (string; opcional)
  - `descricao` (string; obrigatório)
  - `limite` (integer; opcional) · padrão `20`
  - `offset` (integer; opcional) · padrão `0`
- **`bps_consultar_precos_saude`** ✱ — Consulta compras BPS por código CATMAT ou CNPJ da instituição.
  - `cnpj_instituicao` (string; opcional)
  - `codigo_catmat` (string; opcional)
  - `limite` (integer; opcional) · padrão `20`
  - `offset` (integer; opcional) · padrão `0`

## `brasilapi` — 16 ferramenta(s)

BrasilAPI: CEP, CNPJ, DDD, bancos, câmbio, feriados, taxas, FIPE, ISBN, NCM, PIX e Registro.br — dados públicos unificados.

- **`brasilapi_buscar_ncm`** — Busca códigos NCM (Nomenclatura Comum do Mercosul) por descrição ou código. NCM é o código usado para classificar mercadorias em operações de comércio exterior e nota fiscal eletrônica.
  - `busca` (string; obrigatório) · Texto de busca (descrição do produto ou código NCM parcial).
- **`brasilapi_buscar_veiculos_fipe`** — Busca modelos de veículos na tabela FIPE por tipo e marca. Use listar_marcas_fipe para obter o código da marca.
  - `codigo_marca` (string; obrigatório) · Código da marca (obtido de listar_marcas_fipe).
  - `tipo_veiculo` (string; obrigatório) · Tipo de veículo: carros, caminhoes ou motos.
- **`brasilapi_consultar_banco`** — Consulta dados de um banco específico pelo código.
  - `codigo` (integer; obrigatório) · Código do banco (ex: 1 para Banco do Brasil, 341 para Itaú).
- **`brasilapi_consultar_cep`** — Consulta endereço completo a partir de um CEP. Retorna logradouro, bairro, cidade e estado. Aceita CEP com ou sem hífen (ex: 01001-000 ou 01001000).
  - `cep` (string; obrigatório) · CEP com 8 dígitos (ex: 01001000 ou 01001-000).
- **`brasilapi_consultar_cnpj`** — Consulta dados cadastrais de uma empresa pelo CNPJ. Retorna razão social, nome fantasia, situação cadastral, endereço, atividade econômica (CNAE) e capital social. Aceita CNPJ com ou sem formatação.
  - `cnpj` (string; obrigatório) · CNPJ com 14 dígitos (ex: 00000000000191 ou 00.000.000/0001-91).
- **`brasilapi_consultar_cotacao`** — Consulta a cotação de uma moeda em relação ao Real (BRL) em uma data. Use listar_moedas para ver moedas disponíveis. Dados disponíveis a partir de 1984-11-28. Não é possível consultar datas futuras.
  - `data` (string; obrigatório) · Data no formato YYYY-MM-DD (ex: 2024-01-15).
  - `moeda` (string; obrigatório) · Símbolo da moeda (ex: USD, EUR, GBP).
- **`brasilapi_consultar_ddd`** — Consulta quais cidades e estado pertencem a um código DDD. Útil para identificar a localização geográfica de um número de telefone.
  - `ddd` (string; obrigatório) · Código DDD com 2 dígitos (ex: 11, 21, 61).
- **`brasilapi_consultar_feriados`** — Lista todos os feriados nacionais de um ano. Retorna data, nome e tipo de cada feriado.
  - `ano` (integer; obrigatório) · Ano com 4 dígitos (ex: 2024, 2025).
- **`brasilapi_consultar_isbn`** — Consulta dados de um livro pelo ISBN. Busca em múltiplos provedores: CBL, Google Books, Mercado Editorial, Open Library.
  - `isbn` (string; obrigatório) · ISBN-10 ou ISBN-13 (com ou sem hífens).
- **`brasilapi_consultar_pix_participantes`** — Lista todas as instituições participantes do sistema PIX. Retorna ISPB, nome e tipo de participação de cada instituição.
  - sem parâmetros
- **`brasilapi_consultar_registro_br`** — Consulta a disponibilidade de um domínio .br no Registro.br.
  - `dominio` (string; obrigatório) · Nome de domínio (ex: meusite.com.br).
- **`brasilapi_consultar_taxa`** — Consulta uma taxa ou índice oficial da economia brasileira. Taxas disponíveis: SELIC, CDI, IPCA, TR, INPC, IGP-M, entre outras.
  - `sigla` (string; obrigatório) · Sigla da taxa (ex: SELIC, CDI, IPCA).
- **`brasilapi_listar_bancos`** — Lista todos os bancos brasileiros registrados no Banco Central. Retorna código, nome e ISPB de cada banco. Útil para identificar bancos por código ou buscar informações bancárias.
  - sem parâmetros
- **`brasilapi_listar_marcas_fipe`** — Lista as marcas de veículos na tabela FIPE por tipo.
  - `tipo_veiculo` (string; obrigatório) · Tipo de veículo: carros, caminhoes ou motos.
- **`brasilapi_listar_moedas`** — Lista todas as moedas disponíveis para consulta de câmbio. Retorna símbolo e nome de cada moeda para uso em consultar_cotacao.
  - sem parâmetros
- **`brasilapi_listar_tabelas_fipe`** — Lista as tabelas de referência FIPE disponíveis. A tabela mais recente é a primeira da lista. Use o código da tabela em listar_marcas_fipe para filtrar por período.
  - sem parâmetros

## `camara` — 13 ferramenta(s)

Câmara dos Deputados: deputados, proposições, votações, despesas, comissões

- **`camara_agenda_legislativa`** — Consulta a agenda legislativa da Câmara (sessões, audiências, reuniões).
  - `data_fim` (string; opcional) · Data final no formato AAAA-MM-DD.
  - `data_inicio` (string; opcional) · Data inicial no formato AAAA-MM-DD.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`camara_buscar_comissoes`** — Busca comissões e órgãos legislativos da Câmara. Inclui comissões permanentes, temporárias, CPIs e outros órgãos.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `sigla` (string; opcional) · Sigla da comissão (ex: CCJC, CFT, CESP).
  - `tipo` (string; opcional) · Código do tipo de órgão (ex: comissões permanentes).
- **`camara_buscar_deputado`** — Busca detalhes de um deputado federal pelo ID. Retorna informações completas como nome, partido, UF, email e foto.
  - `deputado_id` (integer; obrigatório) · ID do deputado na API da Câmara (ex: 204554).
- **`camara_buscar_proposicao`** ✱ — Busca proposições (PL, PEC, MPV…) na Câmara por tipo, número, ano, palavras-chave ou autor; lista compacta com situação e fonte.
  - `ano` (integer; opcional)
  - `id_deputado_autor` (integer; opcional)
  - `keywords` (string; opcional)
  - `numero` (integer; opcional)
  - `pagina` (integer; opcional) · padrão `1`
  - `sigla_tipo` (string; opcional)
- **`camara_buscar_votacao`** — Busca votações nominais em plenário ou comissões. Filtre por proposição específica ou por período de datas.
  - `data_fim` (string; opcional) · Data final no formato AAAA-MM-DD.
  - `data_inicio` (string; opcional) · Data inicial no formato AAAA-MM-DD.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `proposicao_id` (integer; opcional) · ID da proposição para filtrar votações.
- **`camara_consultar_gastos`** — Busca despesas da Câmara. Exemplos: 'deputado 74646, janeiro de 2024' ou 'ID 74646 ano 2024 mês 1'.
  - `consulta` (string; obrigatório)
- **`camara_consultar_tramitacao`** — Consulta a tramitação de uma proposição legislativa. Mostra o histórico de tramitação incluindo despachos e órgãos.
  - `proposicao_id` (integer; obrigatório) · ID da proposição na API da Câmara.
- **`camara_despesas_deputado`** — Consulta despesas de cota parlamentar (CEAP) de um deputado. Mostra gastos com alimentação, passagens, escritório, etc.
  - `ano` (integer; opcional) · Ano das despesas (ex: 2024).
  - `deputado_id` (integer; obrigatório) · ID do deputado na API da Câmara.
  - `mes` (integer; opcional) · Mês das despesas (1-12).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`camara_detalhar_proposicao`** — Detalha uma proposição legislativa pelo ID. Retorna informações completas: autor, ementa, situação, regime de tramitação e link para o inteiro teor. Use o ID obtido em ``buscar_proposicao``.
  - `proposicao_id` (integer; obrigatório) · ID da proposição na API da Câmara.
- **`camara_frentes_parlamentares`** — Lista frentes parlamentares da Câmara dos Deputados. Frentes parlamentares são associações suprapartidárias de deputados para promover legislação sobre temas específicos.
  - `legislatura` (integer; opcional) · ID da legislatura (ex: 57). Padrão: atual.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`camara_listar_deputados`** — Lista deputados federais em exercício com filtros opcionais. Consulta a API da Câmara dos Deputados para listar parlamentares da legislatura atual ou anteriores.
  - `legislatura` (integer; opcional) · ID da legislatura (ex: 57 para 2023-2027). Padrão: atual.
  - `nome` (string; opcional) · Filtrar por nome do deputado (parcial).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `sigla_partido` (string; opcional) · Filtrar por partido (ex: PT, PL, PSDB).
  - `sigla_uf` (string; opcional) · Filtrar por UF (ex: SP, RJ, PI).
- **`camara_perfil_deputado_completo`** — Retorna perfil parlamentar e dados públicos do gabinete de um deputado federal.
  - `deputado_id` (integer; obrigatório)
- **`camara_votos_nominais`** — Consulta os votos nominais de uma votação específica. Mostra como cada deputado votou (Sim, Não, Abstenção, etc.).
  - `votacao_id` (string; obrigatório) · ID da votação na API da Câmara.

## `compras` — 29 ferramenta(s)

Compras públicas: PNCP, Dados Abertos Compras.gov.br, Contratos.gov.br (licitações, contratos, fornecedores, CATMAT, CATSER, pregões, empenhos).

- **`compras_contratosgovbr_consultar_contrato_id`** — Consulta um contrato específico pelo ID no Contratos.gov.br. Retorna dados completos do contrato: órgão, fornecedor, objeto, valores, vigência, modalidade e fundamento legal.
  - `contrato_id` (integer; obrigatório) · ID numérico do contrato no sistema Contratos.gov.br.
- **`compras_contratosgovbr_consultar_empenhos_contrato`** — Lista empenhos (compromissos orçamentários) de um contrato. Empenhos representam a reserva de dotação orçamentária para pagamento do contrato. Mostra valores empenhados, liquidados e pagos.
  - `contrato_id` (integer; obrigatório) · ID numérico do contrato no Contratos.gov.br.
- **`compras_contratosgovbr_consultar_faturas_contrato`** — Lista faturas (notas fiscais) de um contrato. Mostra as faturas emitidas pelo fornecedor, incluindo valor, glosas, juros, multas e situação de pagamento.
  - `contrato_id` (integer; obrigatório) · ID numérico do contrato no Contratos.gov.br.
- **`compras_contratosgovbr_consultar_historico_contrato`** — Lista termos aditivos e apostilamentos de um contrato. Mostra o histórico de alterações contratuais: prorrogações, acréscimos, supressões e apostilamentos.
  - `contrato_id` (integer; obrigatório) · ID numérico do contrato no Contratos.gov.br.
- **`compras_contratosgovbr_consultar_itens_contrato`** — Lista itens (materiais e serviços) de um contrato. Retorna todos os itens contratados com descrição, quantidade, valor unitário e valor total.
  - `contrato_id` (integer; obrigatório) · ID numérico do contrato no Contratos.gov.br.
- **`compras_contratosgovbr_consultar_terceirizados_contrato`** — Lista trabalhadores terceirizados vinculados a um contrato. Retorna os postos de trabalho terceirizados com função, jornada, salário e custo para a administração.
  - `contrato_id` (integer; obrigatório) · ID numérico do contrato no Contratos.gov.br.
- **`compras_contratosgovbr_listar_contratos_unidade`** — Lista contratos ativos de uma Unidade Gestora (UG) no Contratos.gov.br. Retorna todos os contratos ativos vinculados à UG informada, com dados de fornecedor, objeto, valor e vigência. A API Contratos.gov.br cobre contratos federais gerenciados a partir de 2021.
  - `unidade_codigo` (integer; obrigatório) · Código da Unidade Gestora (UG/UASG) — ex: 110161.
- **`compras_dadosabertos_buscar_contratos`** — Busca contratos no Compras.gov.br (Dados Abertos). Consulta contratos federais por período de vigência. Inclui dados completos: órgão, fornecedor, objeto, valor e prazo.
  - `codigo_orgao` (string; opcional) · Código do órgão (opcional).
  - `data_vigencia_inicial_max` (string; obrigatório) · Início da vigência máxima YYYY-MM-DD (obrigatório).
  - `data_vigencia_inicial_min` (string; obrigatório) · Início da vigência mínima YYYY-MM-DD (obrigatório).
  - `ni_fornecedor` (string; opcional) · CNPJ/CPF do fornecedor (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_dadosabertos_buscar_dispensas`** — Busca compras sem licitação (dispensas e inexigibilidades). Dispensas são compras realizadas sem processo licitatório, conforme previsão legal (art. 24 da Lei 8.666/93 ou art. 75 da Lei 14.133/2021).
  - `ano_aviso` (integer; obrigatório) · Ano do aviso de dispensa (obrigatório, ex: 2020).
  - `co_uasg` (integer; opcional) · Código UASG do órgão (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_dadosabertos_buscar_licitacoes`** — Busca licitações no sistema legado SIASG/ComprasNet (até 2020). Pesquisa licitações federais por período de publicação. Dados históricos do SIASG (Sistema Integrado de Administração de Serviços Gerais).
  - `data_publicacao_final` (string; obrigatório) · Data fim YYYY-MM-DD (obrigatório).
  - `data_publicacao_inicial` (string; obrigatório) · Data início YYYY-MM-DD (obrigatório).
  - `modalidade` (integer; opcional) · Código da modalidade (1=Convite, 2=Tomada de preço, 3=Concorrência, 5=Pregão, 6=Dispensa, 7=Inexigibilidade).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `uasg` (integer; opcional) · Código UASG do órgão (opcional).
- **`compras_dadosabertos_buscar_material_catmat`** ✱ — Busca CATMAT por descrição ou códigos e mantém o filtro no resultado.
  - `codigo_classe` (integer; opcional)
  - `codigo_grupo` (integer; opcional)
  - `descricao` (string; opcional)
  - `pagina` (integer; opcional) · padrão `1`
- **`compras_dadosabertos_buscar_pregoes`** — Busca pregões eletrônicos no SIASG/ComprasNet. Pregões são a modalidade mais utilizada para aquisição de bens e serviços comuns pelo governo federal.
  - `co_uasg` (integer; opcional) · Código UASG do órgão (opcional).
  - `data_edital_final` (string; obrigatório) · Data fim do edital YYYY-MM-DD (obrigatório).
  - `data_edital_inicial` (string; obrigatório) · Data início do edital YYYY-MM-DD (obrigatório).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_dadosabertos_buscar_servico_catser`** — Busca itens no catálogo CATSER (serviços do governo federal). O CATSER é o Catálogo de Serviços usado pelo governo federal para classificar e padronizar a contratação de serviços.
  - `codigo_grupo` (integer; opcional) · Código do grupo CATSER (opcional).
  - `codigo_servico` (integer; opcional) · Código do serviço CATSER (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_dadosabertos_buscar_uasg`** — Busca UASGs (Unidades Administrativas de Serviços Gerais). UASGs são as unidades do governo federal que realizam compras. Use esta ferramenta para encontrar o código UASG de um órgão e filtrar buscas.
  - `codigo_uasg` (string; opcional) · Código da UASG (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `sigla_uf` (string; opcional) · Sigla da UF (ex: SP, RJ, DF) (opcional).
- **`compras_dadosabertos_consultar_fornecedor`** — Consulta fornecedores cadastrados no Compras.gov.br. Busca dados de fornecedores que participam de licitações federais. Pelo menos um filtro (CNPJ ou CPF) deve ser informado.
  - `cnpj` (string; opcional) · CNPJ do fornecedor (opcional).
  - `cpf` (string; opcional) · CPF do fornecedor pessoa física (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_pncp_buscar_atas`** — Busca atas de registro de preço no PNCP por período de vigência. Atas de registro de preço são documentos que registram preços praticados em licitações para aquisições futuras. A busca filtra por período de vigência (não por data de publicação). IMPORTANTE: A API PNCP não suporta busca textual. O…
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final no formato YYYYMMDD (ex: 20250331). Máximo de 365 dias entre as datas.
  - `data_inicial` (string; obrigatório) · Data inicial no formato YYYYMMDD (ex: 20250101). Também aceita YYYY-MM-DD ou DD/MM/YYYY.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `texto` (string; opcional) · Filtro textual local (opcional). Filtra por objeto, órgão ou fornecedor APÓS buscar os resultados da API.
- **`compras_pncp_buscar_atas_atualizadas`** — Busca atas de registro de preço atualizadas no PNCP por período. Diferente de buscar_atas (que filtra por vigência), esta tool filtra pela data de última atualização da ata.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final de atualização, formato YYYYMMDD. Máximo de 365 dias.
  - `data_inicial` (string; obrigatório) · Data inicial de atualização, formato YYYYMMDD.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_pncp_buscar_contratacoes`** — Busca licitações e contratações públicas no PNCP por período e modalidade. Pesquisa no Portal Nacional de Contratações Públicas (Lei 14.133/2021). Cobre contratações federais, estaduais e municipais. IMPORTANTE: A API PNCP não suporta busca textual. O parâmetro 'texto' filtra os resultados…
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final no formato YYYYMMDD (ex: 20250331). Máximo de 365 dias entre as datas.
  - `data_inicial` (string; obrigatório) · Data inicial no formato YYYYMMDD (ex: 20250101). Também aceita YYYY-MM-DD ou DD/MM/YYYY.
  - `modalidade` (integer; obrigatório) · Código da modalidade de contratação (obrigatório). Principais: 6=Pregão Eletrônico, 8=Dispensa, 9=Inexigibilidade, 4=Concorrência Eletrônica, 12=Credenciamento. Use o resource 'data://modalidades' para ver todos os códigos.
  - `modo_disputa` (integer; opcional) · Código do modo de disputa (opcional). 1=Aberto, 2=Fechado, 3=Aberto-Fechado, 4=Dispensa com Disputa.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `texto` (string; opcional) · Filtro textual local (opcional). Filtra por objeto, órgão ou fornecedor APÓS buscar os resultados da API.
  - `uf` (string; opcional) · UF do órgão contratante (ex: SP, RJ, DF). Opcional.
- **`compras_pncp_buscar_contratacoes_abertas`** — Busca licitações com prazo de proposta aberto no PNCP. Retorna contratações cujo período de submissão de propostas ainda não encerrou até a data informada. Útil para fornecedores encontrarem oportunidades de participação.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data limite para propostas abertas, formato YYYYMMDD. Também aceita YYYY-MM-DD ou DD/MM/YYYY.
  - `modalidade` (integer; opcional) · Código da modalidade (opcional). Ex: 6=Pregão Eletrônico.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `texto` (string; opcional) · Filtro textual local (opcional). Filtra por objeto ou órgão.
  - `uf` (string; opcional) · UF do órgão contratante (ex: SP, RJ). Opcional.
- **`compras_pncp_buscar_contratacoes_atualizadas`** — Busca contratações atualizadas no PNCP por período de atualização. Diferente de buscar_contratacoes (que filtra por data de publicação), esta tool filtra pela data de última atualização global da contratação. Útil para acompanhar mudanças em processos já publicados.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final de atualização, formato YYYYMMDD. Máximo de 365 dias.
  - `data_inicial` (string; obrigatório) · Data inicial de atualização, formato YYYYMMDD.
  - `modalidade` (integer; obrigatório) · Código da modalidade de contratação (obrigatório).
  - `modo_disputa` (integer; opcional) · Código do modo de disputa (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `texto` (string; opcional) · Filtro textual local (opcional).
  - `uf` (string; opcional) · UF do órgão contratante (opcional).
- **`compras_pncp_buscar_contratos`** — Busca contratos públicos no PNCP por período. Retorna contratos publicados no Portal Nacional de Contratações Públicas. IMPORTANTE: A API PNCP não suporta busca textual em contratos. O parâmetro 'texto' filtra os resultados localmente.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final no formato YYYYMMDD (ex: 20250331). Máximo de 365 dias entre as datas.
  - `data_inicial` (string; obrigatório) · Data inicial no formato YYYYMMDD (ex: 20250101). Também aceita YYYY-MM-DD ou DD/MM/YYYY.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `texto` (string; opcional) · Filtro textual local (opcional). Filtra por objeto, órgão ou fornecedor APÓS buscar os resultados da API.
- **`compras_pncp_buscar_contratos_atualizados`** — Busca contratos atualizados no PNCP por período de atualização. Diferente de buscar_contratos (que filtra por data de publicação), esta tool filtra pela data de última atualização do contrato.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final de atualização, formato YYYYMMDD. Máximo de 365 dias.
  - `data_inicial` (string; obrigatório) · Data inicial de atualização, formato YYYYMMDD.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `texto` (string; opcional) · Filtro textual local (opcional).
- **`compras_pncp_buscar_instrumentos_cobranca`** — Busca instrumentos de cobrança (notas fiscais) no PNCP. Retorna notas fiscais e outros instrumentos de cobrança vinculados a contratos públicos, por data de inclusão no sistema.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final de inclusão, formato YYYYMMDD. Máximo de 365 dias.
  - `data_inicial` (string; obrigatório) · Data inicial de inclusão, formato YYYYMMDD.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
  - `tipo` (integer; opcional) · Tipo de instrumento de cobrança (opcional).
- **`compras_pncp_buscar_pca`** — Busca Planos de Contratações Anuais (PCA) no PNCP. O PCA é o documento que os órgãos públicos elaboram anualmente listando todas as contratações previstas para o exercício (Lei 14.133/2021).
  - `ano` (integer; obrigatório) · Ano do PCA (ex: 2025, 2026).
  - `codigo_classificacao` (string; opcional) · padrão `0` · Código de classificação superior (padrão "0").
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_pncp_buscar_pca_atualizacao`** — Busca PCAs atualizados no PNCP por período de atualização. Retorna Planos de Contratações Anuais que foram atualizados no período.
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `data_final` (string; obrigatório) · Data final de atualização, formato YYYYMMDD. Máximo de 365 dias.
  - `data_inicial` (string; obrigatório) · Data inicial de atualização, formato YYYYMMDD.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_pncp_buscar_pca_usuario`** — Busca itens de PCA por usuário responsável no PNCP. Retorna itens do Plano de Contratações Anual associados a um usuário específico do sistema.
  - `ano` (integer; obrigatório) · Ano do PCA (ex: 2025, 2026).
  - `cnpj_orgao` (string; opcional) · CNPJ do órgão contratante (opcional).
  - `codigo_classificacao` (string; opcional) · Código de classificação superior (opcional).
  - `id_usuario` (integer; obrigatório) · ID do usuário no sistema PNCP.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão 1).
- **`compras_pncp_consultar_contratacao_detalhe`** — Consulta detalhes de uma contratação específica no PNCP. Busca uma contratação individual usando o CNPJ do órgão, ano e número sequencial. Útil quando se conhece o identificador exato da contratação.
  - `ano` (integer; obrigatório) · Ano da compra.
  - `cnpj` (string; obrigatório) · CNPJ do órgão contratante.
  - `sequencial` (integer; obrigatório) · Número sequencial da compra no ano.
- **`compras_pncp_consultar_fornecedor`** — Consulta informações de um fornecedor de contratações públicas pelo CNPJ. Retorna dados cadastrais do fornecedor no PNCP (Portal Nacional de Contratações Públicas).
  - `cnpj` (string; obrigatório) · CNPJ do fornecedor (com ou sem formatação).
- **`compras_pncp_consultar_orgao`** — Consulta um órgão contratante no PNCP pelo CNPJ. Retorna dados cadastrais do órgão público que realiza contratações. Útil para verificar informações de um órgão antes de filtrar contratações, contratos ou atas. NOTA: A API PNCP só permite consulta por CNPJ exato. Para descobrir o CNPJ de um órgão,…
  - `cnpj` (string; obrigatório) · CNPJ do órgão contratante (14 dígitos, com ou sem formatação).

## `cvm_fundos` — 6 ferramenta(s)

CVM — cadastro de fundos de investimento (~40k fundos, todos registrados na CVM). Consulta SQL via DuckDB. Opt-in: MCP_BRASIL_DATASETS=cvm_fundos.

- **`cvm_fundos_buscar_fundo`** — Busca fundos pelo nome (denominação social) ou CNPJ.
  - `classe` (string; opcional) · Filtra por classe (ex: 'Renda Fixa', 'Ações', 'Multimercado').
  - `limite` (integer; opcional) · padrão `30` · Padrão 30, máx 200.
  - `termo` (string; obrigatório) · Nome (substring accent-insensitive) ou CNPJ.
- **`cvm_fundos_detalhe_fundo`** — Detalhe completo de um fundo pelo CNPJ.
  - `cnpj` (string; obrigatório) · CNPJ do fundo (com ou sem pontuação).
- **`cvm_fundos_info_cvm_fundos`** — Estado do cache local do cadastro de fundos CVM.
  - sem parâmetros
- **`cvm_fundos_refrescar_cvm_fundos`** ✎ — Força re-download do cadastro CVM.
  - sem parâmetros
- **`cvm_fundos_top_fundos_por_pl`** — Ranking de fundos pelo patrimônio líquido.
  - `classe` (string; opcional) · Filtra classe (ex: 'Ações', 'Renda Fixa').
  - `limite` (integer; opcional) · padrão `20` · Top N (padrão 20, máx 100).
- **`cvm_fundos_valores_distintos_cvm`** — Valores distintos de uma coluna categórica.
  - `coluna` (string; obrigatório) · Uma de TP_FUNDO, SIT, CLASSE, CLASSE_ANBIMA, CONDOM, PUBLICO_ALVO, etc.
  - `limite` (integer; opcional) · padrão `100` · Padrão 100, máx 500.

## `dados_gov_br` — 11 ferramenta(s)

Portal Brasileiro de Dados Abertos (dados.gov.br): catálogo central de datasets abertos do governo federal. Busca, listagem e detalhamento de conjuntos de dados, organizações, temas, tags e reusos.

- **`dados_gov_br_buscar_conjuntos`** ✱ — Busca conjuntos de dados e mostra organização real e link oficial, em formato compacto.
  - `id_organizacao` (string; opcional)
  - `nome` (string; opcional)
  - `pagina` (integer; opcional) · padrão `1`
- **`dados_gov_br_buscar_tags`** — Busca tags (etiquetas) usadas para classificar datasets no portal. Tags são palavras-chave associadas a conjuntos de dados para facilitar a descoberta e filtragem.
  - `nome` (string; obrigatório) · Nome ou parte do nome da tag a buscar.
- **`dados_gov_br_detalhar_conjunto`** — Obtém detalhes completos de um conjunto de dados do Portal Dados Abertos. Retorna título, descrição, organização, temas, tags, licença, recursos e datas de atualização. Recursos (arquivos CSV, JSON, etc.) já vêm incluídos. Use buscar_conjuntos() para encontrar o ID do dataset.
  - `conjunto_id` (string; obrigatório) · ID do conjunto de dados.
- **`dados_gov_br_detalhar_organizacao`** — Obtém detalhes de um órgão que publica dados no Portal Dados Abertos. Retorna nome completo, descrição, imagem institucional e contagem de datasets publicados pelo órgão. Use listar_organizacoes() para encontrar o ID do órgão.
  - `organizacao_id` (string; obrigatório) · ID da organização.
- **`dados_gov_br_detalhar_reuso`** — Obtém detalhes de um reuso de dados do portal. Reusos são projetos que utilizam dados abertos: apps, dashboards, artigos científicos, etc. Use listar_reusos() para encontrar o ID do reuso.
  - `reuso_id` (string; obrigatório) · ID do reuso.
- **`dados_gov_br_listar_formatos`** — Lista formatos de arquivo disponíveis no Portal Dados Abertos. Retorna os tipos de formato (CSV, JSON, XML, etc.) usados nos recursos dos conjuntos de dados.
  - sem parâmetros
- **`dados_gov_br_listar_observancia_legal`** — Lista opções de observância legal para datasets. Retorna as bases legais que fundamentam a publicação de dados abertos, como a LAI e a LGPD.
  - sem parâmetros
- **`dados_gov_br_listar_ods`** — Lista os Objetivos de Desenvolvimento Sustentável (ODS) do portal. Os ODS da ONU são usados para classificar datasets quanto ao seu alinhamento com metas globais de desenvolvimento sustentável.
  - sem parâmetros
- **`dados_gov_br_listar_organizacoes`** ✱ — Busca organizações; aplica filtro local aos resultados fuzzy do endpoint do catálogo.
  - `nome` (string; opcional)
  - `pagina` (integer; opcional) · padrão `1`
- **`dados_gov_br_listar_reusos`** — Lista reusos de dados publicados no portal. Reusos são aplicações, dashboards, artigos e outros projetos que utilizam dados abertos do portal.
  - `id_organizacao` (string; opcional) · Filtrar por ID da organização.
  - `nome_autor` (string; opcional) · Filtrar por nome do autor.
  - `nome_reuso` (string; opcional) · Filtrar por nome do reuso.
- **`dados_gov_br_listar_temas`** — Lista temas (grupos temáticos) do Portal Dados Abertos. Retorna categorias como Educação, Saúde, Meio Ambiente, etc. Cada tema agrupa conjuntos de dados relacionados.
  - sem parâmetros

## `datajud` — 12 ferramenta(s)

DataJud (CNJ): processos judiciais, movimentações e assuntos de tribunais

- **`datajud_buscar_medidas_protetivas`** — Busca Medidas Protetivas de Urgência (MPU) na base do DataJud. Pesquisa processos de MPU da Lei Maria da Penha (11.340/2006) e/ou Lei Henry Borel (14.344/2022) por tribunal e período. A API pública do DataJud NÃO expõe dados de partes (nomes, CPFs). Os resultados são estatísticos/processuais.
  - `data_fim` (string; opcional) · Data final no formato AAAA-MM-DD.
  - `data_inicio` (string; opcional) · Data inicial no formato AAAA-MM-DD.
  - `lei` (string; opcional) · padrão `ambas` · Filtro por lei: maria_penha, henry_borel ou ambas. Default: ambas.
  - `size` (integer; opcional) · padrão `10` · Quantidade máxima de resultados (1-100). Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal (ex: tjsp, tjpi, tjrj). Default: tjsp.
- **`datajud_buscar_mpu_concedidas`** — Busca MPUs com decisão de concessão (total ou parcial). Filtra processos de Medidas Protetivas que tiveram movimentos de concessão. Aceita filtro por destinatário: mulher, idoso, criança ou todos. Inclui tanto códigos de movimentos novos (Nov/2024) quanto legados.
  - `data_fim` (string; opcional) · Data final (AAAA-MM-DD).
  - `data_inicio` (string; opcional) · Data inicial (AAAA-MM-DD).
  - `destinatario` (string; opcional) · padrão `todos` · Filtro: mulher, idoso, crianca ou todos. Default: todos.
  - `size` (integer; opcional) · padrão `10` · Quantidade máxima de resultados. Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal (ex: tjsp, tjpi). Default: tjsp.
- **`datajud_buscar_mpu_por_tipo`** — Busca MPUs por tipo de medida protetiva. Tipos disponíveis: afastamento_lar, proibicao_aproximacao, proibicao_contato, proibicao_frequentar, restricao_visitas, alimentos_provisorios, reabilitacao_agressor, monitoramento_eletronico, outras.
  - `data_fim` (string; opcional) · Data final (AAAA-MM-DD).
  - `data_inicio` (string; opcional) · Data inicial (AAAA-MM-DD).
  - `size` (integer; opcional) · padrão `10` · Quantidade máxima de resultados. Default: 10.
  - `tipo_medida` (string; opcional) · padrão `afastamento_lar` · Tipo da medida protetiva. Default: afastamento_lar.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal. Default: tjsp.
- **`datajud_buscar_processo_por_numero`** — Busca um processo específico pelo número unificado (NPU). Retorna detalhes completos incluindo partes, assuntos e movimentações.
  - `numero_processo` (string; obrigatório) · Número do processo (formato livre, ex: 0001234-56.2024.8.26.0100).
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal (ex: tjsp, trf1, stj). Default: tjsp.
- **`datajud_buscar_processos`** — Busca processos judiciais na API pública do DataJud (CNJ). Pesquisa por texto livre: CPF, CNPJ, nome da parte, número do processo ou qualquer termo relacionado ao processo. Requer a variável de ambiente DATAJUD_API_KEY configurada. Cadastre-se em: https://datajud.cnj.jus.br
  - `query` (string; obrigatório) · Termo de busca (CPF, CNPJ, nome, número do processo).
  - `tamanho` (integer; opcional) · padrão `10` · Quantidade máxima de resultados (1-100). Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal (ex: tjsp, trf1, stj). Default: tjsp.
- **`datajud_buscar_processos_avancado`** — Busca avançada de processos com filtros por código e paginação. Permite combinar filtros (classe processual + órgão julgador) e paginar resultados grandes usando search_after (cursor do Elasticsearch). Use as classes processuais do resource data://classes-processuais e os códigos de órgão…
  - `classe_codigo` (integer; opcional) · Código da classe processual (ex: 1116 = Execução Fiscal).
  - `orgao_codigo` (integer; opcional) · Código do órgão julgador (ex: 13597).
  - `search_after` (string; opcional) · Token de paginação retornado pela consulta anterior.
  - `tamanho` (integer; opcional) · padrão `10` · Quantidade de resultados por página (1-10000). Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal (ex: tjsp, trf1, tjdft). Default: tjsp.
- **`datajud_buscar_processos_por_assunto`** — Busca processos por assunto/tema. Exemplos: Direito do Consumidor, Direito Ambiental, Dano Moral, Execução de Título Extrajudicial.
  - `assunto` (string; obrigatório) · Assunto ou tema do processo.
  - `tamanho` (integer; opcional) · padrão `10` · Quantidade máxima de resultados (1-100). Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal. Default: tjsp.
- **`datajud_buscar_processos_por_classe`** — Busca processos por classe processual. Exemplos de classes: Ação Civil Pública, Mandado de Segurança, Habeas Corpus, Execução Fiscal, Recurso Extraordinário.
  - `classe` (string; obrigatório) · Nome da classe processual (ex: Mandado de Segurança).
  - `tamanho` (integer; opcional) · padrão `10` · Quantidade máxima de resultados (1-100). Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal. Default: tjsp.
- **`datajud_buscar_processos_por_orgao`** — Busca processos por órgão julgador (vara, câmara, turma). Exemplos: 1ª Vara Cível, 3ª Câmara de Direito Privado, 1ª Turma Recursal.
  - `orgao_julgador` (string; obrigatório) · Nome do órgão julgador.
  - `tamanho` (integer; opcional) · padrão `10` · Quantidade máxima de resultados (1-100). Default: 10.
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal. Default: tjsp.
- **`datajud_consultar_movimentacoes`** — Consulta movimentações de um processo judicial. Retorna o histórico de andamentos (despachos, decisões, audiências, etc.).
  - `numero_processo` (string; obrigatório) · Número do processo (formato livre).
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal. Default: tjsp.
- **`datajud_estatisticas_mpu`** — Estatísticas agregadas de Medidas Protetivas de Urgência. Retorna totais de MPUs por tribunal, agrupados por classe processual e tipo de decisão (concedida, não concedida, revogada, prorrogada).
  - `ano` (integer; opcional) · Ano para filtrar (ex: 2024). Sem filtro = todos os anos.
  - `tribunal` (string; opcional) · Sigla do tribunal (opcional, default: tjsp).
- **`datajud_timeline_mpu`** — Timeline de movimentos de MPU de um processo específico. Mostra a sequência de decisões sobre a medida protetiva: concessão → prorrogação → revogação, etc.
  - `numero_processo` (string; obrigatório) · Número do processo (formato livre).
  - `tribunal` (string; opcional) · padrão `tjsp` · Sigla do tribunal. Default: tjsp.

## `denasus` — 5 ferramenta(s)

DENASUS: Departamento Nacional de Auditoria do SUS. Atividades de auditoria, relatórios anuais e planos de auditoria interna do Sistema Nacional de Auditoria.

- **`denasus_buscar_auditorias`** — Busca atividades de auditoria do DENASUS (Departamento Nacional de Auditoria do SUS). Consulta atividades de auditoria finalizadas do Sistema Nacional de Auditoria. Os dados são obtidos da página pública do gov.br.
  - `palavra_chave` (string; opcional) · Palavra-chave para filtrar nos títulos. Opcional.
  - `uf` (string; opcional) · Sigla do estado para filtrar (ex: "SP", "RJ"). Opcional.
- **`denasus_informacoes_sna`** — Retorna informações sobre o Sistema Nacional de Auditoria do SUS (SNA). Apresenta a estrutura, competências, base legal e contatos do DENASUS e do Sistema Nacional de Auditoria.
  - sem parâmetros
- **`denasus_listar_planos`** — Lista planos anuais de auditoria interna do DENASUS. Os planos de auditoria definem as ações de controle interno previstas para cada exercício pelo Sistema Nacional de Auditoria.
  - sem parâmetros
- **`denasus_listar_relatorios_anuais`** — Lista relatórios anuais de atividades do DENASUS. Retorna os relatórios consolidados do Departamento Nacional de Auditoria do SUS, com links para PDFs quando disponíveis.
  - sem parâmetros
- **`denasus_verificar_municipio`** — Verifica se um município ou hospital foi alvo de auditoria do DENASUS. Busca nas atividades de auditoria publicadas por referências ao município.
  - `municipio` (string; obrigatório) · Nome do município (ex: "Teresina", "São Paulo").
  - `uf` (string; opcional) · Sigla do estado para refinar a busca (ex: "PI", "SP"). Opcional.

## `diario_oficial` — 11 ferramenta(s)

Diários oficiais: busca em diários municipais (Querido Diário, 5.000+ cidades) e no Diário Oficial da União (DOU federal). Contratos, nomeações, licitações, decretos, portarias e atos administrativos.

- **`diario_oficial_buscar_cidades`** — Busca municípios disponíveis no Querido Diário pelo nome. Retorna os códigos IBGE necessários para filtrar buscas por território.
  - `nome` (string; obrigatório) · Nome (ou parte do nome) da cidade.
- **`diario_oficial_buscar_diario_unificado`** — Busca em diários oficiais federais E municipais simultaneamente. Combina resultados do DOU (federal) e do Querido Diário (municipal) em uma única resposta. Ideal para rastrear a cadeia regulatória: lei federal -> regulamentação -> aplicação municipal.
  - `data_fim` (string; opcional) · Data final YYYY-MM-DD (opcional).
  - `data_inicio` (string; opcional) · Data inicial YYYY-MM-DD (opcional).
  - `escopo` (string; opcional) · padrão `ambos` · "federal" (só DOU), "municipal" (só QD), ou "ambos" (padrão).
  - `territorio_id` (string; opcional) · Código IBGE do município para filtrar QD (opcional).
  - `texto` (string; obrigatório) · Termo de busca (empresa, CNPJ, lei, assunto).
- **`diario_oficial_buscar_diarios`** — Busca em diários oficiais municipais por texto livre. Pesquisa full-text em diários oficiais de 5.000+ municípios brasileiros. Útil para encontrar menções a empresas, pessoas, contratos, licitações, nomeações, exonerações e atos administrativos.
  - `busca_exata` (boolean; opcional) · padrão `True` · Se True, busca termo exato. Se False, busca flexível (padrão True).
  - `data_fim` (string; opcional) · Data final no formato YYYY-MM-DD (opcional).
  - `data_inicio` (string; opcional) · Data inicial no formato YYYY-MM-DD (opcional).
  - `ordenar_por` (string; opcional) · padrão `relevance` · "relevance" (padrão) ou "descending_date" para mais recentes primeiro.
  - `pagina` (integer; opcional) · padrão `0` · Página de resultados (0-indexada, padrão 0).
  - `territorio_id` (string; opcional) · Código IBGE do município (opcional, ex: 3550308 para São Paulo).
  - `texto` (string; obrigatório) · Termo de busca (nome de empresa, CNPJ, pessoa, palavra-chave).
- **`diario_oficial_buscar_diarios_regiao`** — Busca em diários oficiais de múltiplos municípios de uma região. Permite buscar simultaneamente em todas as capitais cobertas, filtrar por UF, ou buscar só nas capitais. Ideal para pesquisas regionais como "licitações no Nordeste" ou "contratos nas capitais do Sul".
  - `capitais_apenas` (boolean; opcional) · padrão `False` · Se True, busca apenas nas capitais cobertas (padrão False).
  - `data_fim` (string; opcional) · Data final YYYY-MM-DD (opcional).
  - `data_inicio` (string; opcional) · Data inicial YYYY-MM-DD (opcional).
  - `texto` (string; obrigatório) · Termo de busca (empresa, CNPJ, palavra-chave).
  - `uf` (string; opcional) · Sigla da UF para filtrar (ex: SP, RJ, BA). Opcional.
- **`diario_oficial_dou_buscar`** — Busca publicações no Diário Oficial da União (federal). Pesquisa em atos oficiais federais: leis, decretos, portarias, nomeações, licitações, contratos e demais atos de todos os poderes e órgãos do governo federal.
  - `campo` (string; opcional) · padrão `TUDO` · Campo de busca — TUDO, TITULO, CONTEUDO.
  - `orgao` (string; opcional) · Nome do órgão publicador (opcional, ex: "Ministério da Saúde").
  - `pagina` (integer; opcional) · padrão `0` · Página de resultados (0-indexada).
  - `periodo` (string; opcional) · padrão `MES` · Período — DIA, SEMANA, MES, ANO.
  - `secao` (string; opcional) · padrão `TODOS` · Seção do DOU — SECAO_1, SECAO_2, SECAO_3, EDICAO_EXTRA, TODOS.
  - `termo` (string; obrigatório) · Texto para buscar (nome, CNPJ, assunto, número de lei).
  - `tipo` (string; opcional) · Tipo de publicação (opcional, ex: "Portaria", "Decreto").
- **`diario_oficial_dou_buscar_avancado`** — Busca avançada no DOU com todos os filtros combinados. Permite combinar texto, seção, órgão, tipo de publicação, campo de busca e intervalo de datas para buscas precisas no DOU.
  - `campo` (string; opcional) · padrão `TUDO` · Campo de busca — TUDO, TITULO, CONTEUDO.
  - `data_fim` (string; opcional) · Data final YYYY-MM-DD (opcional).
  - `data_inicio` (string; opcional) · Data inicial YYYY-MM-DD (opcional).
  - `orgao` (string; opcional) · Nome do órgão publicador (opcional).
  - `pagina` (integer; opcional) · padrão `0` · Página de resultados (0-indexada).
  - `secao` (string; opcional) · padrão `TODOS` · Seção do DOU — SECAO_1, SECAO_2, SECAO_3, EDICAO_EXTRA, TODOS.
  - `termo` (string; opcional) · padrão `` · Texto para buscar (pode ser vazio para listar por filtros).
  - `tipo` (string; opcional) · Tipo de publicação (opcional, ex: "Portaria", "Decreto").
- **`diario_oficial_dou_buscar_por_orgao`** — Busca publicações de um órgão específico no DOU. Lista todos os atos publicados por um órgão federal em um período. Útil para monitorar atividade de ministérios, agências e autarquias.
  - `orgao` (string; obrigatório) · Nome do órgão (ex: "Ministério da Saúde", "IBAMA", "ANVISA").
  - `periodo` (string; opcional) · padrão `MES` · Período — DIA, SEMANA, MES, ANO.
  - `secao` (string; opcional) · padrão `TODOS` · Seção do DOU (SECAO_1, SECAO_2, SECAO_3, TODOS).
- **`diario_oficial_dou_edicao_do_dia`** — Lista publicações de uma edição do DOU por data e seção. Retorna todas as publicações de um dia específico, útil para monitoramento diário do DOU.
  - `data` (string; obrigatório) · Data da edição no formato YYYY-MM-DD.
  - `secao` (string; opcional) · padrão `TODOS` · Seção do DOU (SECAO_1, SECAO_2, SECAO_3, TODOS).
- **`diario_oficial_dou_ler_publicacao`** — Lê o conteúdo completo de uma publicação do DOU. Use o url_titulo retornado pela busca (dou_buscar) para ler o texto integral de uma publicação específica.
  - `url_titulo` (string; obrigatório) · Identificador da publicação (campo url_titulo da busca).
- **`diario_oficial_listar_diarios_recentes`** — Lista publicações recentes de um município sem termo de busca. Retorna os diários oficiais mais recentes de um município específico, sem necessidade de informar um termo de busca. Útil para acompanhar as publicações do dia ou da semana.
  - `data_fim` (string; opcional) · Data final YYYY-MM-DD (opcional).
  - `data_inicio` (string; opcional) · Data inicial YYYY-MM-DD (opcional).
  - `territorio_id` (string; obrigatório) · Código IBGE do município (ex: 3550308 para São Paulo).
- **`diario_oficial_listar_territorios`** — Lista todos os municípios com diários oficiais no Querido Diário. Retorna a lista completa de territórios disponíveis para busca. Use o código IBGE retornado para filtrar buscas em buscar_diarios.
  - sem parâmetros

## `farmacia_popular` — 8 ferramenta(s)

Farmácia Popular do Brasil: consulta de medicamentos gratuitos, farmácias credenciadas por município/UF, busca por indicação terapêutica e informações de elegibilidade do programa.

- **`farmacia_popular_buscar_farmacias`** ✱ — Lista farmácias participantes do Farmácia Popular pela planilha oficial do Ministério da Saúde.
  - `codigo_municipio` (string; opcional) · Código IBGE do município (7 dígitos) ou CNES (6).
  - `codigo_uf` (string; opcional) · UF: sigla (RJ) ou código IBGE (33).
  - `limit` (integer; opcional) · padrão `10` · Itens por página (1 a 20).
  - `municipio` (string; opcional) · Nome do município, alternativa ao código.
  - `offset` (integer; opcional) · padrão `0` · Itens a pular; use o valor de 'Próxima página'.
- **`farmacia_popular_buscar_por_indicacao`** — Busca medicamentos gratuitos por indicação terapêutica (doença/condição). Exemplos de indicações: "hipertensão", "diabetes", "asma", "glaucoma", "contracepção", "osteoporose", "parkinson", "rinite", "dislipidemia".
  - `indicacao` (string; obrigatório) · Nome da doença ou condição (ex: "diabetes", "hipertensão").
- **`farmacia_popular_estatisticas_programa`** — Retorna estatísticas consolidadas do Programa Farmácia Popular. Mostra o total de medicamentos, indicações terapêuticas cobertas e a distribuição de medicamentos por indicação.
  - sem parâmetros
- **`farmacia_popular_farmacia_mais_proxima`** ✱ — Lista farmácias do Farmácia Popular no município (a lista oficial não tem coordenadas para ordenar por distância).
  - `codigo_municipio` (string; obrigatório) · Código IBGE do município (7 dígitos) ou CNES (6).
  - `limit` (integer; opcional) · padrão `10` · Itens por página (1 a 20).
- **`farmacia_popular_listar_medicamentos`** — Lista todos os medicamentos disponíveis no Programa Farmácia Popular. Retorna a lista completa de medicamentos gratuitos organizados por indicação terapêutica. Desde fevereiro de 2023, todos os medicamentos do programa são 100% gratuitos.
  - sem parâmetros
- **`farmacia_popular_municipios_atendidos`** — Lista municípios com farmácias credenciadas ao Farmácia Popular em uma UF. Busca farmácias por estado e agrupa por município, mostrando quantas farmácias credenciadas existem em cada cidade.
  - `codigo_uf` (string; obrigatório) · Código IBGE do estado (ex: "35" para SP, "33" para RJ).
  - `limit` (integer; opcional) · padrão `50` · Número máximo de farmácias a consultar (padrão: 50).
- **`farmacia_popular_verificar_elegibilidade`** — Informa os requisitos para retirar medicamentos no Farmácia Popular. Retorna os documentos necessários, regras de elegibilidade e informações sobre validade da receita. Útil para orientar cidadãos sobre como acessar o programa.
  - sem parâmetros
- **`farmacia_popular_verificar_medicamento`** — Verifica se um medicamento está disponível no Programa Farmácia Popular. Busca pelo nome comercial ou princípio ativo. Se encontrado, mostra detalhes como apresentação, indicação terapêutica e se é gratuito.
  - `nome` (string; obrigatório) · Nome do medicamento ou princípio ativo (ex: "losartana", "metformina").

## `fnde` — 4 ferramenta(s)

Dados do FNDE: matrículas FUNDEB, alimentação escolar (PNAE), livro didático (PNLD) e transporte escolar (PNATE)

- **`fnde_consultar_fundeb_matriculas`** — Consulta matrículas ponderadas do FUNDEB por ano, UF e município. O FUNDEB (Fundo de Manutenção e Desenvolvimento da Educação Básica) distribui recursos com base nas matrículas. Esta tool retorna dados de matrículas por tipo de ensino, rede, carga horária e localização. Dados disponíveis: 2017-2018.
  - `ano` (integer; opcional) · Ano do Censo Escolar (ex: 2017, 2018). Se omitido, retorna todos.
  - `limite` (integer; opcional) · padrão `50` · Máximo de registros a retornar (padrão: 50, máximo: 1000).
  - `municipio` (string; opcional) · Nome parcial do município para busca. Se omitido, todos.
  - `uf` (string; opcional) · Sigla da UF com 2 letras (ex: SP, RJ, MG). Se omitido, todas.
- **`fnde_consultar_pnae_alunos`** — Consulta alunos atendidos pelo PNAE (Programa Nacional de Alimentação Escolar). O PNAE garante alimentação escolar a todos os alunos da educação básica pública. Esta tool retorna a quantidade de alunos atendidos por estado, município e etapa de ensino. Dados disponíveis: 1999 a 2022.
  - `ano` (string; opcional) · Ano de referência como texto (ex: "2022", "2020"). Se omitido, todos.
  - `estado` (string; opcional) · Sigla da UF com 2 letras (ex: SP, BA). Se omitido, todos.
  - `limite` (integer; opcional) · padrão `50` · Máximo de registros a retornar (padrão: 50, máximo: 1000).
  - `municipio` (string; opcional) · Nome parcial do município para busca. Se omitido, todos.
- **`fnde_consultar_pnate_transporte`** — Consulta alunos atendidos pelo PNATE (transporte escolar). O PNATE (Programa Nacional de Apoio ao Transporte do Escolar) repassa recursos para transporte de alunos da educação básica rural. Retorna a quantidade de alunos por UF, município e entidade executora.
  - `limite` (integer; opcional) · padrão `50` · Máximo de registros a retornar (padrão: 50, máximo: 1000).
  - `municipio` (string; opcional) · Nome parcial do município para busca. Se omitido, todos.
  - `uf` (string; opcional) · Sigla da UF com 2 letras (ex: SP, AM). Se omitido, todas.
- **`fnde_consultar_pnld_livros`** — Consulta livros didáticos distribuídos pelo PNLD. O PNLD (Programa Nacional do Livro e do Material Didático) distribui livros didáticos e materiais pedagógicos para escolas públicas. Retorna dados de distribuição por editora, título, quantidade e custo.
  - `ano` (string; opcional) · Ano do programa (ex: "2019", "2020"). Se omitido, todos.
  - `editora` (string; opcional) · Nome parcial da editora. Se omitido, todas.
  - `limite` (integer; opcional) · padrão `50` · Máximo de registros a retornar (padrão: 50, máximo: 1000).
  - `titulo` (string; opcional) · Texto parcial do título do livro. Se omitido, todos.

## `forum_seguranca` — 4 ferramenta(s)

Fórum Brasileiro de Segurança Pública: publicações sobre segurança pública, violência, sistema prisional, Atlas da Violência e Anuário via DSpace API.

- **`forum_seguranca_buscar_por_tema_seguranca`** — Busca publicações dentro de uma comunidade temática específica do FBSP. Permite filtrar publicações por tema (ex: buscar dentro de "Atlas da Violência" ou "Anuário Brasileiro de Segurança Pública"). Use listar_temas_seguranca para obter os UUIDs das comunidades.
  - `comunidade_uuid` (string; obrigatório) · UUID da comunidade (ex: 'd044c00f-7c26-4249-8da4-336e953fe557').
  - `limite` (integer; opcional) · padrão `10` · Máximo de resultados por página (padrão 10, máximo 50).
  - `pagina` (integer; opcional) · padrão `0` · Número da página (começa em 0).
  - `query` (string; opcional) · padrão `` · Termo de busca dentro da comunidade (opcional, vazio retorna todos).
- **`forum_seguranca_buscar_publicacoes_seguranca`** — Busca publicações no repositório do Fórum Brasileiro de Segurança Pública. Pesquisa em 236+ publicações sobre segurança pública, violência, criminalidade, sistema prisional, policiamento e temas relacionados.
  - `limite` (integer; opcional) · padrão `10` · Máximo de resultados por página (padrão 10, máximo 50).
  - `pagina` (integer; opcional) · padrão `0` · Número da página (começa em 0).
  - `query` (string; obrigatório) · Termo de busca (ex: 'feminicídio', 'homicídio', 'policial', 'anuário').
- **`forum_seguranca_detalhar_publicacao_seguranca`** — Detalha uma publicação do repositório do FBSP por UUID. Mostra informações completas: título, autores, resumo, data de publicação, assuntos/palavras-chave e link para acesso.
  - `uuid` (string; obrigatório) · UUID da publicação (obtido via buscar_publicacoes_seguranca).
- **`forum_seguranca_listar_temas_seguranca`** — Lista as comunidades temáticas do Fórum Brasileiro de Segurança Pública. Mostra os 15 temas de pesquisa organizados no repositório (Atlas da Violência, Anuário, Sistema Prisional, etc.) com contagem de publicações.
  - sem parâmetros

## `governadores` — 4 ferramenta(s)

Governadores de todos os estados e DF em exercício — nome, partido, mandato, vice

- **`governadores_consultar_governador`** — Detalhe do governador de uma UF.
  - `uf` (string; obrigatório) · Sigla da UF (ex: 'SP', 'RJ', 'DF').
- **`governadores_governadores_por_partido`** — Lista governadores filtrados por sigla partidária.
  - `partido_sigla` (string; obrigatório) · Sigla do partido (ex: 'PT', 'PL', 'PP', 'MDB').
- **`governadores_listar_governadores`** — Lista todos os 27 governadores em exercício (26 estados + DF).
  - sem parâmetros
- **`governadores_resumo_por_partido`** — Distribuição dos 27 governadores por partido (contagem).
  - sem parâmetros

## `ibama` — 4 ferramenta(s)

IBAMA — autuações ambientais, CTF, ADA, arrecadação TCFA, biomas extra-amazônicos

- **`ibama_buscar_datasets_ibama`** — Busca datasets IBAMA por palavra-chave.
  - `limite` (integer; opcional) · padrão `20` · Máximo (padrão 20, máx 100).
  - `termo` (string; obrigatório) · Palavra-chave (ex: 'infração', 'multa', 'desmatamento').
- **`ibama_datasets_chave_ibama`** — Datasets IBAMA mais usados (curadoria).
  - sem parâmetros
- **`ibama_detalhe_dataset_ibama`** — Detalhe de um dataset IBAMA + URLs para download.
  - `package_id` (string; obrigatório) · Nome do package (ex: 'fiscalizacao-auto-de-infracao').
- **`ibama_listar_datasets_ibama`** — Lista datasets do portal IBAMA.
  - `filtro` (string; opcional) · Substring de filtro.
  - `limite` (integer; opcional) · padrão `50` · Máximo (padrão 50, máx 500).

## `ibge` — 9 ferramenta(s)

Dados do IBGE: estados, municípios, regiões, nomes e agregados estatísticos

- **`ibge_buscar_cnae`** — Busca informações da CNAE (Classificação Nacional de Atividades Econômicas). Se um código é informado, retorna a hierarquia completa da subclasse (seção → divisão → grupo → classe → subclasse) com lista de atividades. Sem código, lista todas as 21 seções da CNAE. Útil para classificar empresas e…
  - `codigo` (string; opcional) · Código CNAE da subclasse (ex: "6201501" para desenvolvimento de software, "9430800" para defesa de direitos). Opcional.
- **`ibge_buscar_municipios`** — Busca todos os municípios de um estado pela sigla da UF. Retorna a lista de municípios com código IBGE e nome. O Brasil tem ~5.570 municípios distribuídos em 27 UFs.
  - `uf` (string; obrigatório) · Sigla do estado com 2 letras (ex: SP, RJ, PI, BA).
- **`ibge_consultar_agregado`** ✱ — Consulta indicadores agregados do IBGE e devolve período e link direto da API. Indicadores comuns: populacao, pib, pib_per_capita e area_territorial. O padrão retorna o período mais recente; use periodos='-6' ou anos explícitos para uma série histórica. Para outros agregados, informe agregado_id e…
  - `agregado_id` (integer; opcional) · padrão `0`
  - `indicador` (string; opcional) · padrão ``
  - `localidade` (string; opcional) · padrão `all`
  - `nivel` (string; opcional) · padrão `estado`
  - `periodos` (string; opcional) · padrão `-1`
  - `variavel_id` (integer; opcional) · padrão `0`
- **`ibge_consultar_nome`** — Consulta a frequência de um nome ao longo das décadas no Brasil. Dados do Censo Demográfico do IBGE. Mostra quantas pessoas foram registradas com esse nome em cada período de 10 anos (de 1930 até 2010).
  - `nome` (string; obrigatório) · Nome a consultar (ex: João, Maria, Pedro).
- **`ibge_listar_estados`** — Lista todos os 27 estados brasileiros com sigla, nome e região. Consulta dados geográficos do IBGE. Útil para obter siglas de UF, nomes de estados e suas regiões.
  - sem parâmetros
- **`ibge_listar_pesquisas`** — Lista as pesquisas e agregados disponíveis no IBGE. Retorna os IDs de pesquisa e agregados que podem ser usados com a tool consultar_agregado(). Útil para descobrir quais dados estatísticos estão disponíveis.
  - sem parâmetros
- **`ibge_listar_regioes`** — Lista as 5 macro-regiões do Brasil. Regiões: Norte, Nordeste, Centro-Oeste, Sudeste, Sul.
  - sem parâmetros
- **`ibge_obter_malha`** — Obtém metadados geográficos de uma região do Brasil. Retorna centroide, área territorial, bounding box e URL para download do GeoJSON da malha. Aceita código IBGE de estado, município ou região.
  - `codigo` (string; obrigatório) · Código IBGE da região (ex: "35" para SP, "3550308" para São Paulo capital, "3" para região Sudeste, "BR" para Brasil).
- **`ibge_ranking_nomes`** — Mostra o ranking dos nomes mais populares do Brasil. Dados do Censo Demográfico do IBGE. Pode filtrar por estado ou município (usando o código IBGE) e por sexo.
  - `localidade` (string; opcional) · Código IBGE do estado ou município (opcional). Ex: "33" para RJ, "3550308" para São Paulo capital.
  - `sexo` (string; opcional) · Filtrar por sexo: "M" para masculino, "F" para feminino (opcional).

## `imunizacao` — 10 ferramenta(s)

SI-PNI / Programa Nacional de Imunizações: registros de vacinação, calendário nacional, vacinas do SUS, metas de cobertura vacinal. Dados do OpenDataSUS (CKAN) e Elasticsearch público.

- **`imunizacao_buscar_datasets_pni`** — Busca datasets do Programa Nacional de Imunizações no OpenDataSUS. Pesquisa no portal CKAN por datasets de vacinação, doses aplicadas, cobertura vacinal e outros dados do PNI.
  - `limite` (integer; opcional) · padrão `10` · Número máximo de resultados (padrão: 10).
  - `query` (string; opcional) · padrão `imunização PNI` · Palavra-chave (ex: "imunização", "doses aplicadas", "PNI").
- **`imunizacao_buscar_vacinacao`** — Busca registros individuais de vacinação no Elasticsearch público do PNI. Acessa o índice público de imunização do Ministério da Saúde com dados anonimizados de vacinação (principalmente Covid-19 e rotina).
  - `dose` (string; opcional) · Descrição da dose (ex: "1ª Dose", "Reforço"). Opcional.
  - `limite` (integer; opcional) · padrão `20` · Número máximo de registros (padrão: 20).
  - `municipio` (string; opcional) · Nome do município. Opcional.
  - `uf` (string; opcional) · Sigla da UF (ex: "SP", "PI"). Opcional.
  - `vacina` (string; opcional) · Nome da vacina (ex: "Covid-19", "Influenza"). Opcional.
- **`imunizacao_calendario_vacinacao`** — Retorna o Calendário Nacional de Vacinação do SUS completo. Mostra todas as vacinas organizadas por grupo (criança, adolescente, adulto/idoso, gestante), com doses, idades e doenças prevenidas.
  - sem parâmetros
- **`imunizacao_consultar_doses_dataset`** — Consulta dados de um dataset PNI específico no OpenDataSUS. Primeiro obtém os recursos do dataset, depois consulta o DataStore do primeiro recurso disponível.
  - `dataset_id` (string; obrigatório) · Nome (slug) do dataset PNI (ex: do output de buscar_datasets_pni).
  - `limite` (integer; opcional) · padrão `20` · Número máximo de registros (padrão: 20).
  - `query` (string; opcional) · Busca textual nos registros. Opcional.
- **`imunizacao_consultar_vacina`** — Consulta detalhes de uma vacina específica do SUS. Busca por sigla (ex: "BCG", "Penta") ou nome (ex: "hepatite", "meningocócica"). Retorna indicação, doses, faixa etária, via de administração e doenças prevenidas.
  - `nome` (string; obrigatório) · Sigla ou nome da vacina (ex: "BCG", "tríplice viral", "HPV").
- **`imunizacao_estatisticas_por_faixa_etaria`** — Estatísticas de vacinação por faixa etária em uma localidade. Agrega registros de vacinação pelo sexo biológico do paciente como proxy para distribuição demográfica.
  - `municipio_ibge` (string; opcional) · Código IBGE do município. Opcional.
  - `uf` (string; opcional) · Sigla da UF (ex: "SP"). Opcional.
- **`imunizacao_estatisticas_por_vacina`** — Estatísticas de doses aplicadas por tipo de vacina em uma localidade. Usa agregação do Elasticsearch para contar doses por vacina. Filtros por UF e/ou código IBGE do município.
  - `municipio_ibge` (string; opcional) · Código IBGE do município (ex: "220040"). Opcional.
  - `uf` (string; opcional) · Sigla da UF (ex: "SP", "RJ"). Opcional.
- **`imunizacao_listar_vacinas_sus`** — Lista todas as vacinas disponíveis no SUS pelo Programa Nacional de Imunizações. Retorna a lista completa de vacinas do calendário nacional, incluindo sigla, nome, número de doses e via de administração.
  - sem parâmetros
- **`imunizacao_metas_cobertura`** — Mostra as metas de cobertura vacinal definidas pelo Ministério da Saúde. Cada vacina tem uma meta mínima de cobertura (% da população-alvo vacinada). Metas abaixo de 95% indicam risco de surtos de doenças prevenidas.
  - sem parâmetros
- **`imunizacao_verificar_esquema_vacinal`** — Verifica quais vacinas uma pessoa deveria ter tomado conforme sua idade. Consulta o calendário nacional e lista todas as vacinas recomendadas até a idade informada, com número de doses e detalhes.
  - `idade` (integer; obrigatório) · Idade em anos completos (ex: 4, 12, 65).

## `inep` — 4 ferramenta(s)

Dados do INEP: IDEB por estado/região, catálogo de microdados (Censo Escolar, ENEM, SAEB, ENADE), indicadores educacionais

- **`inep_consultar_ideb`** — Gera URLs para download dos resultados do IDEB. O IDEB (Índice de Desenvolvimento da Educação Básica) é o principal indicador de qualidade da educação básica brasileira (escala 0-10). Combina desempenho no SAEB com taxas de aprovação. O INEP não possui API REST. Esta tool gera as URLs oficiais…
  - `ano` (integer; opcional) · Ano IDEB (bienal: 2005, 2007, ..., 2023). Se omitido, último disponível (2023).
  - `etapa` (string; opcional) · Etapa de ensino. Opções: "anos_iniciais" (1º-5º ano), "anos_finais" (6º-9º ano), "ensino_medio". Se omitido, todas.
  - `nivel` (string; opcional) · Nível de agregação. Opções: "brasil" (nacional), "regioes_ufs" (por estado), "municipios", "escolas". Se omitido, retorna brasil e regioes_ufs.
- **`inep_gerar_url_download_inep`** — Gera a URL de download para um dataset específico de microdados INEP. Use a tool listar_microdados_inep para ver os datasets e anos disponíveis.
  - `ano` (integer; obrigatório) · Ano dos microdados (ex: 2023).
  - `dataset` (string; obrigatório) · Código do dataset. Opções: "censo_escolar", "enem", "saeb", "censo_superior", "enade", "encceja".
- **`inep_listar_indicadores_educacionais`** — Lista os indicadores educacionais calculados pelo INEP. O INEP calcula anualmente 7 indicadores educacionais derivados do Censo Escolar, com granularidade por escola, município e UF. São a base para análises de qualidade da educação básica.
  - sem parâmetros
- **`inep_listar_microdados_inep`** — Lista todos os datasets de microdados do INEP disponíveis para download. O INEP publica microdados completos de todas as avaliações e censos educacionais em formato CSV comprimido (ZIP). Inclui: Censo Escolar, ENEM, SAEB, Censo da Educação Superior, ENADE e ENCCEJA. Cada dataset tem múltiplos anos…
  - sem parâmetros

## `inep_censo_escolar` — 7 ferramenta(s)

Censo Escolar 2023 (Inep): ~180k escolas com infraestrutura e matrículas. Consulta SQL via DuckDB local. Opt-in: MCP_BRASIL_DATASETS=inep_censo_escolar.

- **`inep_censo_escolar_buscar_escolas`** — Busca escolas no Censo por filtros combinados.
  - `dependencia` (integer; opcional) · 1=Federal, 2=Estadual, 3=Municipal, 4=Privada.
  - `limite` (integer; opcional) · padrão `50` · Padrão 50, máx 200.
  - `localizacao` (integer; opcional) · 1=Urbana, 2=Rural.
  - `municipio` (string; opcional) · Nome do município (substring, accent-insensitive).
  - `nome` (string; opcional) · Substring do nome da escola (accent-insensitive).
  - `uf` (string; opcional) · Sigla da UF (ex: "SP").
- **`inep_censo_escolar_escola_detalhe`** — Detalhe de uma escola pelo código CO_ENTIDADE. Retorna atributos principais: identificação, localização, infraestrutura.
  - `co_entidade` (integer; obrigatório) · Código INEP da escola.
- **`inep_censo_escolar_info_censo_escolar`** — Estado do cache local do Censo Escolar.
  - sem parâmetros
- **`inep_censo_escolar_refrescar_censo_escolar`** ✎ — Força re-download do Censo Escolar (ignora TTL).
  - sem parâmetros
- **`inep_censo_escolar_resumo_uf`** — Resumo de escolas por dependência em uma UF.
  - `uf` (string; obrigatório) · Sigla da UF.
- **`inep_censo_escolar_top_municipios_por_escolas`** — Top N municípios de uma UF com mais escolas.
  - `limite` (integer; opcional) · padrão `20` · Padrão 20, máx 100.
  - `uf` (string; obrigatório) · Sigla da UF.
- **`inep_censo_escolar_valores_distintos_censo`** — Valores distintos de uma coluna categórica do Censo.
  - `coluna` (string; obrigatório) · Ex: SG_UF, TP_DEPENDENCIA, NO_MUNICIPIO.
  - `limite` (integer; opcional) · padrão `100` · Padrão 100, máx 500.

## `inep_enem` — 6 ferramenta(s)

ENEM 2023 (Inep): microdados de ~3,9M inscritos com notas e perfil socioeconômico. Consulta SQL via DuckDB. Dataset pesado — ~2,5 GB descomprimido. Opt-in: MCP_BRASIL_DATASETS=inep_enem.

- **`inep_enem_info_enem`** — Estado do cache local dos microdados ENEM.
  - sem parâmetros
- **`inep_enem_media_notas_por_grupo`** — Média das 5 notas agrupada por coluna categórica (ex: TP_ESCOLA, TP_COR_RACA).
  - `coluna` (string; obrigatório) · Coluna categórica. Permitidas: TP_ESCOLA, TP_COR_RACA, TP_SEXO, TP_FAIXA_ETARIA, TP_LINGUA.
  - `uf` (string; opcional) · Filtra UF da prova (opcional).
- **`inep_enem_media_notas_uf`** — Média das 4 áreas + redação para inscritos cuja prova foi em uma UF. Considera apenas presentes em ambos os dias (TP_PRESENCA_* = 1 para CN e LC).
  - `uf` (string; obrigatório) · Sigla da UF de realização da prova (ex: 'SP').
- **`inep_enem_refrescar_enem`** ✎ — Força re-download dos microdados ENEM. Pode levar 10+ min.
  - sem parâmetros
- **`inep_enem_top_municipios_por_media`** — Top municípios de uma UF pela média total (soma das 5 notas). Filtra municípios com pelo menos ``minimo_participantes`` inscritos presentes para reduzir ruído estatístico.
  - `limite` (integer; opcional) · padrão `20` · Top N (padrão 20, máx 100).
  - `minimo_participantes` (integer; opcional) · padrão `100` · Mínimo de inscritos presentes por município (padrão 100).
  - `uf` (string; obrigatório) · Sigla da UF.
- **`inep_enem_valores_distintos_enem`** — Valores distintos de uma coluna categórica dos microdados ENEM.
  - `coluna` (string; obrigatório) · Ex: SG_UF_PROVA, TP_COR_RACA, TP_ESCOLA, TP_SEXO.
  - `limite` (integer; opcional) · padrão `100` · Padrão 100, máx 500.

## `inpe` — 4 ferramenta(s)

INPE — Instituto Nacional de Pesquisas Espaciais: focos de queimadas, alertas de desmatamento DETER, dados históricos PRODES e satélites.

- **`inpe_alertas_deter`** ✱ — Consulta alertas públicos DETER no WFS oficial do TerraBrasilis. As camadas públicas/anônimas encontradas estão disponíveis para Amazônia e Cerrado. Por padrão, consulta os últimos 12 meses; exibe até 20 registros.
  - `bioma` (string; opcional)
  - `data_fim` (string; opcional)
  - `data_inicio` (string; opcional)
  - `estado` (string; opcional)
- **`inpe_buscar_focos_queimadas`** ✱ — Busca focos de fogo nos CSVs diários oficiais do Programa Queimadas/INPE. O intervalo aceita até 7 dias; limite de retorno entre 1 e 100. Os horários são GMT/UTC e os CSVs são listados no portal oficial de dados abertos.
  - `data_fim` (string; opcional)
  - `data_inicio` (string; opcional)
  - `estado` (string; opcional)
  - `limite` (integer; opcional) · padrão `50`
  - `satelite` (string; opcional)
- **`inpe_consultar_desmatamento`** ✱ — Consulta PRODES anual pelo WFS oficial e agrega área por UF e classe. A fonte pública contém polígonos estaduais; não fornece o recorte municipal usado pela antiga descrição da tool. O ano padrão é o último ano completo.
  - `ano` (integer; opcional)
  - `bioma` (string; opcional)
  - `estado` (string; opcional)
- **`inpe_dados_satelite`** ✱ — Lista os satélites com detecções no CSV diário mais recente do INPE.
  - sem parâmetros

## `ipeadata` — 5 ferramenta(s)

IPEADATA — base macro, regional e social do Ipea com milhares de séries históricas

- **`ipeadata_buscar_serie`** — Busca séries IPEADATA pelo **início** do nome (prefixo exato, case-sensitive). Use para descobrir o ``SERCODIGO`` de uma série antes de consultar valores. Exemplo: termo='IPCA' retorna apenas séries cujo nome começa com 'IPCA'. Limitação da API: IPEADATA OData rejeita ``contains()`` — só…
  - `limite` (integer; opcional) · padrão `30` · Máximo de resultados (padrão 30, máx 100).
  - `termo` (string; obrigatório) · Prefixo exato do nome da série (case-sensitive).
- **`ipeadata_metadados_serie`** — Retorna metadados detalhados de uma série IPEADATA.
  - `codigo` (string; obrigatório) · SERCODIGO (ex: 'PRECOS12_IPCA12').
- **`ipeadata_series_populares`** — Lista séries IPEADATA de uso mais frequente (catálogo curado, offline).
  - sem parâmetros
- **`ipeadata_ultimo_valor`** — Retorna apenas o último valor disponível da série. Útil para painéis/dashboards que precisam só do ponto mais recente.
  - `codigo` (string; obrigatório) · SERCODIGO.
- **`ipeadata_valores_serie`** — Retorna valores históricos de uma série IPEADATA (mais recentes primeiro).
  - `codigo` (string; obrigatório) · SERCODIGO.
  - `limite` (integer; opcional) · padrão `60` · Máximo de pontos (padrão 60 ≈ 5 anos mensais, máx 1000).

## `isp_rj` — 6 ferramenta(s)

ISP-RJ — estatísticas criminais mensais por CISP do RJ desde 1991. Consulta SQL via DuckDB local. Opt-in: MCP_BRASIL_DATASETS=isp_rj.

- **`isp_rj_indicadores_municipio`** — Indicadores principais de um município no RJ em um período.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `mes` (integer; opcional) · Mês (1-12). Omita para ano inteiro (somado).
  - `municipio` (string; obrigatório) · Nome do município (substring, accent-insensitive).
- **`isp_rj_info_isp_rj`** — Estado do cache local do ISP-RJ.
  - sem parâmetros
- **`isp_rj_ranking_municipios`** — Ranking de municípios do RJ por um indicador criminal em um ano.
  - `ano` (integer; obrigatório) · Ano.
  - `indicador` (string; obrigatório) · Nome da coluna (ex: 'hom_doloso', 'feminicidio', 'total_roubos').
  - `limite` (integer; opcional) · padrão `15` · Top N (padrão 15, máx 92 — número de municípios do RJ).
- **`isp_rj_refrescar_isp_rj`** ✎ — Força re-download da base ISP-RJ.
  - sem parâmetros
- **`isp_rj_serie_temporal`** — Série mensal de um indicador (estado todo ou município específico).
  - `ano_inicio` (integer; opcional) · padrão `2020` · Ponto de partida (padrão 2020).
  - `indicador` (string; obrigatório) · Nome do indicador (ex: 'hom_doloso').
  - `municipio` (string; opcional) · Filtra município (opcional — omita p/ RJ todo).
- **`isp_rj_valores_distintos_isp`** — Valores distintos de uma coluna categórica.
  - `coluna` (string; obrigatório) · Uma de cisp, aisp, risp, munic, mcirc, regiao, ano, mes.
  - `limite` (integer; opcional) · padrão `100` · Padrão 100, máx 500.

## `jurisprudencia` — 6 ferramenta(s)

Jurisprudência: busca de acórdãos, súmulas e decisões no STF, STJ e TST

- **`jurisprudencia_buscar_informativos`** — Busca informativos de jurisprudência dos tribunais superiores. Informativos são resumos periódicos das decisões mais relevantes. Atualmente busca via acórdãos com filtro por informativo.
  - `query` (string; opcional) · Termos de busca (opcional).
  - `tribunal` (string; opcional) · padrão `stf` · Tribunal (stf, stj, tst). Default: stf.
- **`jurisprudencia_buscar_jurisprudencia_stf`** — Busca jurisprudência no Supremo Tribunal Federal (STF). Pesquisa acórdãos do STF por ementa, tema ou termos jurídicos. Suporta operadores: E, OU, NÃO, aspas para expressão exata, ~ para busca fuzzy, $ para curinga. Exemplos: "direito E privacidade", "súmula vinculante", "ADPF 153".
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (default: 1).
  - `query` (string; obrigatório) · Termos de busca (suporta operadores lógicos).
  - `tamanho` (integer; opcional) · padrão `10` · Resultados por página (default: 10).
- **`jurisprudencia_buscar_jurisprudencia_stj`** ✱ — Consulta SCON uma vez por página e retorna até cinco decisões em cartões compactos.
  - `pagina` (integer; opcional) · padrão `1`
  - `query` (string; obrigatório)
  - `tamanho` (integer; opcional) · padrão `10`
- **`jurisprudencia_buscar_jurisprudencia_tst`** ✱ — Busca acórdãos na API do portal oficial e limita páginas a cinco cartões.
  - `pagina` (integer; opcional) · padrão `1`
  - `query` (string; obrigatório)
  - `tamanho` (integer; opcional) · padrão `10`
- **`jurisprudencia_buscar_repercussao_geral`** — Busca temas de repercussão geral do STF. Repercussão geral são temas que o STF reconhece como relevantes e cuja decisão se aplica a todos os processos similares.
  - `query` (string; opcional) · Busca por texto no tema (opcional).
  - `tema` (integer; opcional) · Número do tema específico (opcional).
- **`jurisprudencia_buscar_sumulas`** — Busca súmulas dos tribunais superiores. Pesquisa súmulas do STF (incluindo vinculantes).
  - `query` (string; opcional) · Filtro por texto da súmula (opcional).
  - `tribunal` (string; opcional) · padrão `stf` · Tribunal (stf). Default: stf.

## `mj` — 4 ferramenta(s)

MJSP — SINESP (ocorrências criminais), INFOPEN (prisional), PROCONs (Sindec), armas e segurança pública nacional

- **`mj_buscar_datasets_mj`** — Busca datasets MJ por palavra-chave.
  - `limite` (integer; opcional) · padrão `20` · Máximo (padrão 20, máx 100).
  - `termo` (string; obrigatório) · Palavra-chave (ex: 'armas', 'prisional', 'sinesp').
- **`mj_datasets_chave_mj`** — Lista curada dos datasets MJ mais importantes (offline).
  - sem parâmetros
- **`mj_detalhe_dataset_mj`** — Detalhe completo de um dataset MJ + URLs dos recursos.
  - `package_id` (string; obrigatório) · Nome do package (ex: 'sistema-nacional-de-estatisticas-de-seguranca-publica').
- **`mj_listar_datasets_mj`** — Lista datasets do portal do Ministério da Justiça.
  - `filtro` (string; opcional) · Substring para filtrar.
  - `limite` (integer; opcional) · padrão `50` · Máximo (padrão 50, máx 500).

## `noticias` — 4 ferramenta(s)

Notícias via RSS — Câmara, Senado, Agência Brasil, BCB (política, economia, governo)

- **`noticias_buscar_noticias`** — Filtra notícias de uma fonte por termo no título ou descrição.
  - `fonte` (string; obrigatório) · Chave da fonte.
  - `limite` (integer; opcional) · padrão `20` · Máximo (padrão 20).
  - `termo` (string; obrigatório) · Palavra-chave a buscar (case-insensitive).
- **`noticias_listar_fontes`** — Lista todas as fontes RSS disponíveis, agrupadas por categoria.
  - sem parâmetros
- **`noticias_resumo_politica`** — Resumo consolidado das últimas notícias políticas (Câmara + Senado + Agência Brasil).
  - `limite_por_fonte` (integer; opcional) · padrão `5` · Itens por fonte (padrão 5, máx 20).
- **`noticias_ultimas_noticias`** — Últimas notícias de uma fonte RSS.
  - `fonte` (string; obrigatório) · Chave da fonte (veja ``listar_fontes``). Ex: 'camara_ultimas', 'senado_ultimas', 'agencia_brasil_politica'.
  - `limite` (integer; opcional) · padrão `20` · Máximo de itens (padrão 20, máx 100).

## `opendatasus` — 7 ferramenta(s)

OpenDataSUS: portal de dados abertos do SUS (CKAN API). Busca e consulta de datasets de saúde pública — hospitais, leitos, vacinação, SRAG, qualidade da água e agravos de notificação.

- **`opendatasus_buscar_com_filtro`** — Busca registros no DataStore filtrando por um campo específico. Útil para filtrar dados por UF, município, ano, etc.
  - `campo` (string; obrigatório) · Nome do campo para filtrar (ex: "uf", "municipio", "ano").
  - `limite` (integer; opcional) · padrão `20` · Número máximo de registros (padrão: 20).
  - `resource_id` (string; obrigatório) · UUID do recurso DataStore.
  - `valor` (string; obrigatório) · Valor exato do filtro (ex: "SP", "2024").
- **`opendatasus_buscar_datasets`** — Busca datasets no portal OpenDataSUS por palavra-chave. O OpenDataSUS é o portal de dados abertos do SUS com datasets sobre hospitais, leitos, vacinação, epidemiologia, qualidade da água e mais.
  - `limite` (integer; opcional) · padrão `10` · Número máximo de resultados (padrão: 10).
  - `query` (string; obrigatório) · Palavra-chave para busca (ex: "vacinação", "leitos", "srag").
- **`opendatasus_consultar_datastore`** — Consulta registros de um recurso DataStore no OpenDataSUS. Permite acessar dados tabulares de datasets que possuem DataStore ativado. Use detalhar_dataset primeiro para obter o resource_id.
  - `limite` (integer; opcional) · padrão `20` · Número máximo de registros (padrão: 20).
  - `offset` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
  - `query` (string; opcional) · Busca textual nos registros (opcional).
  - `resource_id` (string; obrigatório) · UUID do recurso (obtido via detalhar_dataset).
- **`opendatasus_consultar_srag`** — Consulta dados de SRAG (Síndrome Respiratória Aguda Grave) no OpenDataSUS. Acessa diretamente o dataset SRAG sem necessidade de buscar o resource_id manualmente. Permite filtrar por UF e ano epidemiológico.
  - `ano` (string; opcional) · Ano epidemiológico (ex: "2024"). Opcional.
  - `limite` (integer; opcional) · padrão `20` · Número máximo de registros (padrão: 20).
  - `uf` (string; opcional) · Sigla da UF para filtrar (ex: "SP", "RJ"). Opcional.
- **`opendatasus_consultar_vacinacao`** — Consulta dados de vacinação contra Covid-19 no OpenDataSUS. Acessa diretamente o dataset de vacinação sem necessidade de buscar o resource_id manualmente. Filtros por UF e município são opcionais.
  - `limite` (integer; opcional) · padrão `20` · Número máximo de registros (padrão: 20).
  - `municipio` (string; opcional) · Nome do município para filtrar. Opcional.
  - `uf` (string; opcional) · Sigla da UF para filtrar (ex: "SP", "RJ"). Opcional.
- **`opendatasus_detalhar_dataset`** — Detalha um dataset específico do OpenDataSUS. Mostra título, descrição, tags, recursos (arquivos) disponíveis e links para download.
  - `dataset_id` (string; obrigatório) · Nome (slug) ou UUID do dataset (ex: "hospitais-leitos").
- **`opendatasus_listar_datasets_conhecidos`** — Lista os datasets mais importantes do OpenDataSUS. Retorna uma lista curada dos principais datasets disponíveis: hospitais/leitos, vacinação, SRAG, SISAGUA (água) e SINAN (agravos).
  - sem parâmetros

## `opensky` — 6 ferramenta(s)

OpenSky Network — voos ao vivo sobre o Brasil via ADS-B (rede colaborativa)

- **`opensky_chegadas_aeroporto`** — Chegadas em um aeroporto nas últimas N horas.
  - `horas` (integer; opcional) · padrão `6` · Janela (padrão 6, máximo 168).
  - `icao_aeroporto` (string; obrigatório) · Código ICAO.
- **`opensky_info_opensky`** — Metadados do feature OpenSky (bbox, rate limits, cobertura).
  - sem parâmetros
- **`opensky_partidas_aeroporto`** — Partidas de um aeroporto nas últimas N horas.
  - `horas` (integer; opcional) · padrão `6` · Janela no passado (padrão 6, máximo 168).
  - `icao_aeroporto` (string; obrigatório) · Código ICAO (ex: SBGR, SBKP, SBGL, SBBR).
- **`opensky_rastrear_aeronave`** — Trajetória live de uma aeronave.
  - `icao24` (string; obrigatório) · Endereço ICAO 24-bit (6 chars hex).
- **`opensky_voos_aeronave`** — Histórico de voos de uma aeronave nos últimos N dias.
  - `dias` (integer; opcional) · padrão `7` · Janela (padrão 7, máximo 30).
  - `icao24` (string; obrigatório) · Endereço ICAO 24-bit (6 chars hex).
- **`opensky_voos_ao_vivo_brasil`** — Aeronaves ativas sobre o Brasil agora (ADS-B live).
  - `limite` (integer; opcional) · padrão `50` · Máx linhas (padrão 50, máximo 200).

## `redator` — 5 ferramenta(s)

Redação oficial: ofício, despacho, portaria, parecer, nota técnica

- **`redator_consultar_pronome_tratamento`** — Retorna o pronome de tratamento correto para um cargo público. Segue a tabela oficial do Manual de Redação da Presidência (3ª edição). REGRAS IMPORTANTES: - "Excelentíssimo" é reservado APENAS para os 3 Chefes de Poder (Presidente da República, do Congresso Nacional e do STF) - Demais autoridades:…
  - `cargo` (string; obrigatório) · Cargo do destinatário (ex: "Governador", "Secretário", "Juiz").
- **`redator_formatar_data_extenso`** — Formata a data atual no padrão oficial brasileiro por extenso. Segue o Manual de Redação: nome da cidade (sem sigla da UF na data), dia ordinal se for 1º, cardinal sem zero à esquerda para os demais, mês com inicial minúscula, ponto-final ao término.
  - `cidade` (string; opcional) · padrão `Brasília` · Nome da cidade. Default: Brasília.
  - `estado` (string; opcional) · padrão `DF` · Sigla do estado (UF). Default: DF.
- **`redator_gerar_numeracao`** — Gera a numeração oficial de um documento. Segue o padrão do Manual de Redação: TIPO Nº NÚMERO/ANO/SIGLAS. Siglas do setor vão da menor para a maior hierarquia. Nota: Na 3ª edição do Manual, "memorando" e "aviso" foram abolidos. Ambos são automaticamente convertidos para "OFÍCIO".
  - `ano` (integer; opcional) · Ano do documento (default: ano atual).
  - `numero` (integer; obrigatório) · Número sequencial do documento.
  - `setor` (string; opcional) · padrão `` · Siglas do setor (ex: SAA/SE/MT). Opcional.
  - `tipo` (string; obrigatório) · Tipo do documento (oficio, despacho, portaria, parecer, nota_tecnica, ata). Aceita "memorando" por retrocompatibilidade.
- **`redator_listar_tipos_documento`** — Lista todos os tipos de documento oficial suportados. Na 3ª edição do Manual de Redação, "memorando" e "aviso" foram abolidos como tipos distintos — tudo é "ofício" agora.
  - sem parâmetros
- **`redator_validar_documento`** — Valida se um documento segue as normas de redação oficial. Verifica aspectos formais conforme o Manual de Redação (3ª edição): data por extenso, fecho adequado, numeração, gerúndios, parágrafos.
  - `texto` (string; obrigatório) · Texto do documento para validar.
  - `tipo` (string; obrigatório) · Tipo do documento (oficio, despacho, portaria, parecer, nota_tecnica, ata).

## `rename` — 5 ferramenta(s)

RENAME: Relação Nacional de Medicamentos Essenciais do SUS. Consulta de medicamentos disponíveis no SUS por nome, princípio ativo ou grupo terapêutico, com informações de apresentação e posologia.

- **`rename_buscar_medicamento_rename`** — Busca medicamentos na RENAME (Relação Nacional de Medicamentos Essenciais) do SUS. Pesquisa por nome comercial ou princípio ativo. A RENAME lista os medicamentos que devem estar disponíveis em todas as unidades do SUS.
  - `nome` (string; obrigatório) · Nome do medicamento ou princípio ativo (ex: "paracetamol", "insulina").
- **`rename_estatisticas_rename`** — Retorna estatísticas consolidadas da RENAME. Mostra o total de medicamentos, grupos terapêuticos, distribuição por via de administração e disponibilidade em UBS.
  - sem parâmetros
- **`rename_listar_grupos_terapeuticos`** — Lista todos os grupos terapêuticos da RENAME. Retorna a lista completa de categorias de medicamentos na Relação Nacional de Medicamentos Essenciais.
  - sem parâmetros
- **`rename_listar_por_grupo_terapeutico`** — Lista medicamentos da RENAME por grupo terapêutico. Exemplos de grupos: "antibióticos", "anti-hipertensivos", "antidiabéticos", "antidepressivos", "analgésicos", "antiparasitários".
  - `grupo` (string; obrigatório) · Nome do grupo terapêutico (busca parcial, ex: "antibió").
- **`rename_verificar_disponibilidade_sus`** — Verifica se um medicamento está na RENAME e disponível no SUS. Útil para saber se um medicamento deve ser fornecido gratuitamente nas Unidades Básicas de Saúde (UBS) ou apenas em unidades especializadas.
  - `nome` (string; obrigatório) · Nome do medicamento ou princípio ativo (ex: "losartana").

## `saude` — 15 ferramenta(s)

CNES/DataSUS: estabelecimentos de saúde, profissionais, leitos, urgências, resumo de rede municipal e comparação. Epidemiologia: alertas InfoDengue (dengue/chikungunya/zika), InfoGripe (SRAG), catálogo DATASUS, doenças SINAN e geocódigos de municípios.

- **`saude_buscar_alertas_dengue`** — Busca alertas epidemiológicos de dengue, chikungunya ou zika (InfoDengue). Consulta a API do InfoDengue (Fiocruz/FGV) para obter alertas semanais de arboviroses em um município. Retorna nível de alerta, casos estimados, incidência por 100 mil habitantes e número reprodutivo (Rt).
  - `ano_fim` (integer; opcional) · Ano epidemiológico final. Se omitido, usa o ano atual.
  - `ano_inicio` (integer; opcional) · Ano epidemiológico inicial (ex: 2024). Se omitido, usa o ano atual.
  - `doenca` (string; opcional) · padrão `dengue` · Doença a consultar: "dengue", "chikungunya" ou "zika" (padrão: "dengue").
  - `municipio` (string; obrigatório) · Nome do município (ex: "Rio de Janeiro", "Fortaleza").
  - `semana_fim` (integer; opcional) · padrão `52` · Semana epidemiológica final (1-52, padrão: 52).
  - `semana_inicio` (integer; opcional) · padrão `1` · Semana epidemiológica inicial (1-52, padrão: 1).
- **`saude_buscar_estabelecimento_por_cnes`** — Consulta os dados completos de um estabelecimento pelo código CNES. Retorna detalhes como endereço, telefone, CNPJ, coordenadas geográficas, tipo de gestão e data de atualização. Útil para obter informações de contato e localização precisa de um estabelecimento específico.
  - `cnes` (string; obrigatório) · Código CNES do estabelecimento (7 dígitos, ex: "1234567").
- **`saude_buscar_estabelecimentos`** ✱ — Lista estabelecimentos de saúde cadastrados no CNES por município ou UF.
  - `codigo_municipio` (string; opcional) · Código do município: IBGE com 7 dígitos (ex.: 3304557) ou CNES com 6 dígitos.
  - `codigo_uf` (string; opcional) · Código IBGE da UF com 2 dígitos (ex.: 33 para RJ).
  - `limit` (integer; opcional) · padrão `10` · Itens por página (1 a 20).
  - `offset` (integer; opcional) · padrão `0` · Quantos itens pular; use o valor indicado em 'Próxima página'.
  - `status` (integer; opcional) · 1 = ativos, 0 = desativados; omita para ambos.
- **`saude_buscar_municipio_geocodigo`** — Busca o geocódigo IBGE de um município pelo nome. Pesquisa no cadastro de 5.570 municípios brasileiros (IBGE) de forma insensível a acentos. Útil para obter o geocódigo necessário em consultas ao InfoDengue e outros sistemas.
  - `nome` (string; obrigatório) · Nome ou parte do nome do município (ex: "São Paulo", "campinas").
  - `uf` (string; opcional) · Sigla da UF para filtrar (ex: "SP", "RJ"). Se omitido, busca em todos.
- **`saude_buscar_por_coordenadas`** — Busca estabelecimentos próximos a uma coordenada geográfica. Busca estabelecimentos no município e ordena pela distância estimada em relação ao ponto informado. Requer código IBGE do município pois a API CNES não suporta busca direta por coordenadas.
  - `codigo_municipio` (string; obrigatório) · Código IBGE do município (ex: "220040" para Teresina).
  - `latitude` (number; obrigatório) · Latitude do ponto de referência (ex: -5.0892).
  - `limit` (integer; opcional) · padrão `20` · Número máximo de resultados (padrão: 20, máximo: 100).
  - `longitude` (number; obrigatório) · Longitude do ponto de referência (ex: -42.8019).
  - `offset` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
- **`saude_buscar_por_tipo`** — Busca estabelecimentos de saúde por tipo específico. Use listar_tipos_estabelecimento() para ver os códigos disponíveis. Exemplos: "05" Hospital Geral, "02" Centro de Saúde/UBS, "73" Pronto Atendimento, "70" Centro de Atenção Psicossocial (CAPS).
  - `codigo_municipio` (string; opcional) · Código IBGE do município (ex: "355030" para São Paulo).
  - `codigo_tipo` (string; obrigatório) · Código do tipo de estabelecimento (ex: "05" para Hospital Geral).
  - `codigo_uf` (string; opcional) · Código IBGE do estado (ex: "35" para SP).
  - `limit` (integer; opcional) · padrão `20` · Número máximo de resultados (padrão: 20, máximo: 100).
  - `offset` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
- **`saude_buscar_profissionais`** — Busca profissionais de saúde cadastrados no CNES/DataSUS. **Nota:** O endpoint /cnes/profissionais foi descontinuado pela API do DataSUS. Esta tool retorna uma mensagem informativa.
  - `cnes` (string; opcional) · Código CNES do estabelecimento (ex: "1234567").
  - `codigo_municipio` (string; opcional) · Código IBGE do município (ex: "355030").
  - `limit` (integer; opcional) · padrão `20` · Número máximo de resultados (padrão: 20, máximo: 100).
  - `offset` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
- **`saude_buscar_situacao_gripe`** — Busca a situação atual de síndrome respiratória aguda grave (SRAG/gripe). Consulta dados do InfoGripe (Fiocruz) com alertas semanais por UF sobre a situação de síndromes gripais, incluindo nível de alerta, casos estimados e tendência. Fonte: boletim semanal InfoGripe.
  - sem parâmetros
- **`saude_buscar_urgencias`** ✱ — Lista unidades de urgência no CNES (tipos 42, 73 e 76: SAMU/móvel, pronto atendimento, regulação).
  - `codigo_municipio` (string; opcional) · Código do município: IBGE com 7 dígitos (ex.: 3304557) ou CNES com 6 dígitos.
  - `codigo_uf` (string; opcional) · Código IBGE da UF com 2 dígitos (ex.: 33 para RJ).
  - `limit` (integer; opcional) · padrão `10` · Itens por página (1 a 20).
  - `offset` (integer; opcional) · padrão `0` · Itens a pular em cada tipo de urgência; use o valor de 'Próxima página'.
- **`saude_comparar_municipios`** — Compara a infraestrutura de saúde entre 2 a 5 municípios. Para cada município, busca total de estabelecimentos, leitos existentes, leitos SUS e profissionais, apresentando uma tabela comparativa.
  - `codigos_municipios` (lista de string; obrigatório) · Lista de 2 a 5 códigos IBGE de municípios (ex: ["355030", "330455"] para São Paulo e Rio).
- **`saude_consultar_leitos`** — Consulta hospitais e leitos cadastrados no DataSUS. Retorna dados sobre leitos existentes e leitos SUS por hospital, incluindo tipo de unidade e natureza jurídica. Útil para análise de capacidade hospitalar.
  - `limit` (integer; opcional) · padrão `20` · Número máximo de resultados (padrão: 20, máximo: 1000).
  - `offset` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
- **`saude_listar_bases_datasus`** — Lista as principais bases de dados do DATASUS. Retorna um catálogo das 9 bases de dados mais relevantes do DATASUS, incluindo sigla, nome, descrição, cobertura temporal e dimensões disponíveis. Útil para entender quais dados de saúde existem no Brasil.
  - sem parâmetros
- **`saude_listar_doencas_notificaveis`** — Lista doenças de notificação compulsória registradas no SINAN. Retorna as doenças e agravos que devem ser notificados ao Sistema de Informação de Agravos de Notificação (SINAN). Filtre por categoria para focar em tipos específicos (ex: "Arbovirose", "Respiratória").
  - `categoria` (string; opcional) · Filtrar por categoria (ex: "Arbovirose", "Respiratória", "Zoonose", "Ocupacional", "Infecciosa", "Parasitária", "Alimentar", "Externa"). Se omitido, retorna todas.
- **`saude_listar_tipos_estabelecimento`** — Lista todos os tipos de estabelecimento de saúde do CNES. Retorna a tabela de tipos (código e descrição) usados na classificação dos estabelecimentos de saúde do SUS, como hospitais, UBS, CAPS, etc.
  - sem parâmetros
- **`saude_resumo_rede_municipal`** ✱ — Conta estabelecimentos de saúde ativos do município por tipo (CNES), sem totais nacionais.
  - `codigo_municipio` (string; obrigatório) · Código IBGE (7 dígitos) ou CNES (6 dígitos) do município.

## `senado` — 29 ferramenta(s)

Senado Federal: senadores, matérias, votações, comissões, agenda plenária

- **`senado_agenda_comissoes`** — Consulta a agenda de comissões do Senado para uma data.
  - `data` (string; obrigatório) · Data no formato AAAAMMDD (ex: 20240315).
- **`senado_agenda_plenario`** — Consulta a agenda do plenário do Senado para um mês.
  - `ano` (string; obrigatório) · Ano (ex: 2024).
  - `mes` (string; obrigatório) · Mês (01-12).
- **`senado_buscar_materia`** ✱ — Busca matérias no endpoint atual de processos legislativos do Senado; retorna resultados compactos com link oficial.
  - `ano` (string; opcional)
  - `keywords` (string; opcional)
  - `numero` (string; opcional)
  - `sigla_tipo` (string; opcional)
  - `tramitando` (boolean; opcional) · padrão `False`
- **`senado_buscar_senador`** — Busca detalhes de um senador pelo código. Retorna perfil completo com nome, partido, UF, contato e mandato.
  - `codigo` (string; obrigatório) · Código do senador na API do Senado.
- **`senado_buscar_senador_por_nome`** — Busca senadores em exercício pelo nome. Pesquisa parcial no nome dos senadores da legislatura atual.
  - `nome` (string; obrigatório) · Nome ou parte do nome do senador.
- **`senado_consultar_materia`** — Pesquisa processos legislativos do Senado por identificador ou assunto; informa situação e links oficiais.
  - `consulta` (string; obrigatório)
- **`senado_consultar_tramitacao_materia`** — Consulta a tramitação de uma matéria legislativa no Senado. Mostra o histórico de tramitação com datas, locais e situações.
  - `codigo` (string; obrigatório) · Código da matéria na API do Senado.
- **`senado_despesas_senador`** — Consulta gastos agrupados de um senador na API administrativa oficial do Senado. Retorna totais da CEAPS, despesas fora da cota, benefícios e quadro de pessoal. Omissão do ano consulta o exercício mais recente disponibilizado pelo Senado.
  - `ano` (integer; opcional)
  - `codigo` (integer; obrigatório)
- **`senado_detalhe_comissao`** — Obtém detalhes de uma comissão do Senado.
  - `codigo` (string; obrigatório) · Código da comissão na API do Senado.
- **`senado_detalhe_materia`** ✱ — Obtém detalhes do processo legislativo pelo ID do processo ou pela sigla/número/ano da matéria.
  - `codigo` (string; obrigatório)
- **`senado_detalhe_votacao`** — Obtém detalhes de uma votação do Senado, incluindo placar.
  - `codigo_sessao` (string; obrigatório) · Código da sessão de votação.
- **`senado_emendas_materia`** — Lista emendas apresentadas a uma matéria legislativa do Senado. Retorna emendas com autor, tipo, decisão e link para o documento.
  - `codigo` (string; obrigatório) · Código da matéria na API do Senado.
- **`senado_legislatura_atual`** — Consulta informações da legislatura atual do Senado.
  - sem parâmetros
- **`senado_listar_blocos`** — Lista blocos parlamentares (coalizões) do Senado Federal. Retorna os blocos ativos com partidos integrantes.
  - sem parâmetros
- **`senado_listar_comissoes`** — Lista comissões do Senado Federal. Inclui comissões permanentes, temporárias, CPIs e subcomissões.
  - sem parâmetros
- **`senado_listar_liderancas`** — Lista lideranças do Senado Federal. Retorna líderes de partidos, blocos e governo com seus cargos.
  - sem parâmetros
- **`senado_listar_senadores`** — Lista todos os senadores em exercício no Senado Federal. Retorna a lista completa de senadores da legislatura atual com partido e UF.
  - sem parâmetros
- **`senado_listar_votacoes`** — Lista votações do plenário do Senado em um ano.
  - `ano` (string; obrigatório) · Ano das votações (ex: 2024).
- **`senado_membros_comissao`** — Lista membros de uma comissão do Senado.
  - `codigo` (string; obrigatório) · Código da comissão na API do Senado.
- **`senado_partidos_senado`** — Lista partidos com representação no Senado Federal. Retorna os partidos ordenados pelo número de senadores em exercício.
  - sem parâmetros
- **`senado_perfil_senador_completo`** — Retorna perfil público, contato, dados de mandato e página oficial do senador.
  - `codigo` (string; obrigatório)
- **`senado_relatorias_senador`** — Consulta matérias de relatoria de um senador. Retorna as matérias para as quais o senador foi designado relator.
  - `codigo` (string; obrigatório) · Código do senador na API do Senado.
- **`senado_reunioes_comissao`** — Lista reuniões de uma comissão do Senado.
  - `codigo` (string; obrigatório) · Código da comissão na API do Senado.
- **`senado_textos_materia`** — Lista textos e documentos de uma matéria legislativa. Retorna links para os documentos oficiais (texto original, emendas, pareceres, etc.).
  - `codigo` (string; obrigatório) · Código da matéria na API do Senado.
- **`senado_tipos_materia`** — Lista os tipos de matéria legislativa do Senado. Retorna as siglas e descrições dos principais tipos de proposição.
  - sem parâmetros
- **`senado_ufs_senado`** — Lista unidades federativas com representação no Senado Federal. Retorna os estados ordenados pela sigla com o número de senadores em exercício.
  - sem parâmetros
- **`senado_votacoes_recentes`** — Lista votações do Senado em uma data específica.
  - `data` (string; obrigatório) · Data no formato AAAAMMDD (ex: 20240315).
- **`senado_votacoes_senador`** — Consulta votações em que um senador participou.
  - `codigo` (string; obrigatório) · Código do senador na API do Senado.
- **`senado_votos_materia`** — Consulta votações de uma matéria legislativa no Senado. Mostra resultados com placar (Sim/Não/Abstenção).
  - `codigo` (string; obrigatório) · Código da matéria na API do Senado.

## `siconfi` — 7 ferramenta(s)

Finanças públicas subnacionais: RREO, RGF, DCA de municípios/estados via Tesouro Nacional

- **`siconfi_anexos_populares`** — Lista os anexos RREO e RGF mais consultados (referência rápida, offline).
  - sem parâmetros
- **`siconfi_consultar_dca`** — Consulta DCA (Declaração de Contas Anuais) de um ente. DCA é a prestação anual detalhada — receitas, despesas por função, ativos, passivos, patrimônio.
  - `anexo` (string; opcional) · Anexo específico (ex: "DCA-Anexo I-AB" para balanço orçamentário).
  - `ente_id` (integer; obrigatório) · Código IBGE do ente.
  - `exercicio` (integer; obrigatório) · Ano de referência.
- **`siconfi_consultar_rgf`** — Consulta RGF (Relatório de Gestão Fiscal — LRF) de um ente. RGF verifica limites da LRF: despesa de pessoal, dívida consolidada, garantias e operações de crédito.
  - `anexo` (string; opcional) · Anexo específico (ex: "RGF-Anexo 01" para despesa com pessoal).
  - `ente_id` (integer; obrigatório) · Código IBGE do ente.
  - `esfera` (string; opcional) · Filtra por esfera.
  - `exercicio` (integer; obrigatório) · Ano do relatório.
  - `periodicidade` (string; opcional) · padrão `Q` · Q=quadrimestral (padrão), S=semestral.
  - `periodo` (integer; obrigatório) · Quadrimestre (1-3) ou semestre (1-2).
  - `poder` (string; opcional) · padrão `E` · E=Executivo (padrão), L=Legislativo, J=Judiciário, M=MP, D=Defensoria.
  - `simplificado` (boolean; opcional) · padrão `False` · Se True, usa "RGF Simplificado".
- **`siconfi_consultar_rreo`** — Consulta RREO (Relatório Resumido da Execução Orçamentária) de um ente. RREO é publicado bimestralmente (6 períodos/ano) e consolida receitas e despesas. Use para análises de execução orçamentária municipal/estadual.
  - `anexo` (string; opcional) · Anexo específico (ex: "RREO-Anexo 03"). Omita para retornar todos.
  - `ente_id` (integer; obrigatório) · Código IBGE do ente (obter via listar_entes).
  - `esfera` (string; opcional) · Filtra por esfera (U/E/M/D).
  - `exercicio` (integer; obrigatório) · Ano do relatório (ex: 2024).
  - `periodo` (integer; obrigatório) · Bimestre (1-6). Ex: 1=Jan-Fev, 6=Nov-Dez.
  - `simplificado` (boolean; opcional) · padrão `False` · Se True, usa "RREO Simplificado" (prefeituras < 50k hab).
- **`siconfi_extrato_entregas`** — Lista situação das entregas declaratórias (RREO, RGF, DCA) de um ente no ano. Útil para checar quais relatórios já foram declarados antes de consultá-los.
  - `ano` (integer; obrigatório) · Exercício de referência.
  - `ente_id` (integer; obrigatório) · Código IBGE do ente.
- **`siconfi_listar_anexos_relatorios`** — Catálogo de anexos disponíveis (RREO/RGF/DCA) por esfera — referência.
  - sem parâmetros
- **`siconfi_listar_entes`** — Lista entes federados declarantes do SICONFI (União, estados, DF, municípios). Retorna nome, código IBGE, UF, esfera e população. Use esse cód. IBGE como ``id_ente`` nas demais tools (consultar_rreo, consultar_rgf, consultar_dca).
  - `tipo` (string; opcional) · Filtra por esfera — "U" União, "E" Estado, "M" Município, "D" DF.
  - `uf` (string; opcional) · Filtra por UF (ex: "SP"). Opcional.

## `sinesp` — 6 ferramenta(s)

SINESP/MJSP: datasets de segurança pública (homicídios, estupros, roubos, furtos, tráfico, sistema penitenciário) via API CKAN do Ministério da Justiça e Segurança Pública.

- **`sinesp_buscar_datasets_mjsp`** ✱ — Busca datasets PF/PRF nas páginas oficiais atuais; outras consultas dependem do CKAN do MJSP.
  - `limite` (integer; opcional) · padrão `10`
  - `texto` (string; obrigatório)
- **`sinesp_detalhar_dataset_mjsp`** ✱ — Detalha um conjunto MJSP; aceita ID Dados.gov.br para PF e rótulos PF/PRF.
  - `dataset_id` (string; obrigatório)
- **`sinesp_listar_datasets_grupo_seguranca`** ✱ — Lista datasets do grupo de segurança pública quando a API CKAN do MJSP está disponível.
  - `grupo` (string; opcional) · padrão `seguranca-publica`
- **`sinesp_listar_datasets_mjsp`** ✱ — Lista datasets do portal MJSP; inclui as páginas oficiais PF e PRF se o CKAN não responder.
  - sem parâmetros
- **`sinesp_listar_datasets_organizacao`** ✱ — Lista datasets de PF/PRF nas páginas oficiais atuais; `org_id` aceita dpf/dprf.
  - `org_id` (string; obrigatório)
- **`sinesp_listar_organizacoes_mjsp`** ✱ — Lista organizações MJSP; em falha CKAN mostra os pontos oficiais PF/PRF sem inventar contagens.
  - sem parâmetros

## `spu_geo` — 4 ferramenta(s)

SPU GeoPortal: terrenos de marinha, acrescidos, marginais, ilhas federais, praias, manguezais e localização de imóveis da União. Consulta geoespacial via GeoServer WMS (GetFeatureInfo) da Secretaria do Patrimônio da União.

- **`spu_geo_buscar_imoveis_area_spu`** — Lista imóveis cadastrados da União dentro de uma área (bbox). Consulta a camada `vw_imv_localizacao_imovel_p` (pontos geocodificados de imóveis da SPU) dentro do retângulo fornecido.
  - `bbox` (string; obrigatório) · "minLon,minLat,maxLon,maxLat" em EPSG:4326 (decimal degrees). Exemplo: "-43.3,-23.0,-43.1,-22.8" (zona portuária do Rio).
  - `limite` (integer; opcional) · padrão `20` · Máximo de imóveis a retornar (padrão 20, máximo razoável ~100).
- **`spu_geo_consultar_ponto_spu`** — Verifica se um ponto (lat, lon) cai em terras da União. Consulta as principais camadas territoriais da SPU (terrenos de marinha, acrescidos, marginais, ilhas federais, praias, manguezais) e reporta em quais o ponto está contido.
  - `lat` (number; obrigatório) · Latitude em graus decimais (EPSG:4326).
  - `lon` (number; obrigatório) · Longitude em graus decimais (EPSG:4326).
- **`spu_geo_detalhar_camada_spu`** — Retorna metadados detalhados de uma camada do GeoPortal SPU.
  - `camada_id` (string; obrigatório) · Identificador curto (ex: 'terreno_marinha', 'imovel_localizacao').
- **`spu_geo_listar_camadas_spu`** — Lista as camadas geoespaciais disponíveis no GeoPortal SPU. Retorna o catálogo curado de camadas com identificador curto, nome completo no GeoServer, tipo de geometria e descrição. Use o campo `id` nas demais tools para referenciar a camada.
  - sem parâmetros

## `spu_imoveis` — 4 ferramenta(s)

Imóveis da União (Raio-X APF / Gov360): consulta de imóveis federais por órgão, UF, município, regime de utilização (aforamento, ocupação, imóvel funcional, etc.) e tipo de destinação. Dados consolidados do SPUnet/SIAPA republicados mensalmente pelo MGI em repositorio.dados.gov.br.

- **`spu_imoveis_buscar_imoveis_spu`** — Lista imóveis da União filtrados por órgão, UF, município, regime ou tipo. Todos os parâmetros são opcionais e combináveis (AND lógico). Pelo menos um filtro é **altamente recomendado** — sem filtros, retorna apenas os primeiros `limite` registros.
  - `limite` (integer; opcional) · padrão `30` · Máximo de imóveis a retornar (padrão 30, máximo 200).
  - `municipio` (string; opcional) · Substring do nome do município (ex: "Rio de Janeiro", "brasília").
  - `orgao_sigla` (string; opcional) · Sigla do órgão ou órgão superior (ex: "MEC", "MD", "MGI"). Compara case-insensitive contra `orgao_superior_sigla` e `orgao_sigla`.
  - `regime` (string; opcional) · Substring do regime de utilização (ex: "aforamento", "imóvel funcional", "cessão", "uso em serviço público").
  - `tipo_destinacao` (string; opcional) · Substring do tipo (ex: "apartamento", "terreno", "fazenda").
  - `uf` (string; opcional) · Sigla da UF (ex: "DF", "SP", "RJ").
- **`spu_imoveis_info_dataset_spu`** — Metadados do dataset de patrimônio da União (Raio-X APF). Retorna total de imóveis, mês(es) de referência e URLs originais do dataset republicado pelo MGI em repositorio.dados.gov.br.
  - sem parâmetros
- **`spu_imoveis_resumo_orgaos_spu`** — Agrega o patrimônio da União por órgão superior.
  - `top` (integer; opcional) · padrão `15` · Quantidade de órgãos a exibir no ranking (padrão 15).
- **`spu_imoveis_resumo_ufs_spu`** — Agrega o patrimônio da União por UF.
  - sem parâmetros

## `spu_siapa` — 8 ferramenta(s)

SIAPA/SPIUNET consolidado: ~813k imóveis da União com consulta SQL via DuckDB local. Inclui dominiais (aforamento/ocupação) e uso especial. Opt-in: MCP_BRASIL_DATASETS=spu_siapa.

- **`spu_siapa_buscar_imoveis_siapa`** — Busca imóveis da União no SIAPA consolidado por filtros combinados. Cobre imóveis **dominiais** (em aforamento/ocupação com particulares) e de **uso especial** (órgãos federais). Cobertura superior ao dataset Raio-X APF: ~787k imóveis vs 54k. Pelo menos um filtro é **altamente recomendado** — sem…
  - `classe` (string; opcional) · 'Dominial' (92%) ou 'Uso Especial' (8%).
  - `conceituacao` (string; opcional) · Conceituação do terreno — ex: 'Marinha', 'Acrescido de Marinha', 'Marginal de Rio', 'Nacional Interior'. **Atenção:** 'Ilha' NÃO é um valor — ilhas federais vivem em 'Nacional Interior' ou na feature `spu_geo`.
  - `limite` (integer; opcional) · padrão `30` · Máximo de linhas (padrão 30, máximo 200).
  - `municipio` (string; opcional) · Nome do município (substring, accent-insensitive).
  - `regime` (string; opcional) · Regime de utilização — ex: 'Aforamento', 'Inscrição de Ocupação', 'Concessão de Direito Real de Uso'.
  - `rip` (string; opcional) · RIP do imóvel (match exato ou prefixo).
  - `uf` (string; opcional) · UF (sigla). Ex: 'RJ', 'SP', 'DF'.
- **`spu_siapa_info_spu_siapa`** — Estado do cache local do dataset SIAPA/SPU. Retorna tamanho, número de linhas, idade do cache e frescor. Não faz download — apenas introspecta o estado local.
  - sem parâmetros
- **`spu_siapa_refrescar_spu_siapa`** ✎ — Força re-download do dataset SIAPA (ignora TTL). Use quando souber que os dados mudaram antes do ciclo de 30d.
  - sem parâmetros
- **`spu_siapa_resumo_conceituacao_siapa`** — Agrega imóveis SIAPA por conceituação do terreno (marinha, marginal, etc.).
  - `uf` (string; opcional) · Filtra por UF (opcional).
- **`spu_siapa_resumo_regime_siapa`** — Agrega imóveis SIAPA por regime de utilização (opcionalmente por UF).
  - `uf` (string; opcional) · Filtra por UF (opcional). Se omitido, retorna Brasil todo.
- **`spu_siapa_resumo_uf_siapa`** — Agrega imóveis SIAPA por UF — contagem, área e breakdown dominial/uso especial.
  - sem parâmetros
- **`spu_siapa_top_municipios_siapa`** — Top municípios de uma UF por número de imóveis da União.
  - `top` (integer; opcional) · padrão `20` · Quantidade de municípios (padrão 20, máx 100).
  - `uf` (string; obrigatório) · UF (sigla obrigatória).
- **`spu_siapa_valores_distintos_siapa`** — Descobre os valores reais de uma coluna categórica do SIAPA. Use **antes** de `buscar_imoveis_siapa` quando não souber o nome exato de um regime, conceituação, tipo ou classe. Retorna os valores únicos ordenados por frequência — o que existe de fato na base vem primeiro.
  - `coluna` (string; obrigatório) · Nome da coluna. Valores permitidos: 'classe', 'regime_utilizacao', 'conceituacao_terreno', 'tipo_imovel', 'proprietario_oficial', 'nivel_precisao', 'uf'.
  - `top` (integer; opcional) · padrão `30` · Máximo de valores a retornar (padrão 30).

## `tabua_mares` — 7 ferramenta(s)

Tábua de marés — previsão de marés para portos do litoral brasileiro

- **`tabua_mares_buscar_portos`** — Busca informações detalhadas de portos específicos pelo ID. Retorna dados como localização geográfica, fuso horário e nível médio do mar.
  - `ids` (lista de string; obrigatório) · Lista de IDs de portos (ex: ['pb01', 'al01', 'rj02']).
- **`tabua_mares_consultar_tabua_mare`** — Consulta a tábua de marés de um porto para dias específicos de um mês. Retorna os horários e níveis de maré alta e baixa para cada dia solicitado. Use listar_portos primeiro para descobrir o ID do porto desejado.
  - `dias` (string; obrigatório) · Dias no formato '1,2,3' ou '1,5-13' (dias específicos e/ou intervalos).
  - `mes` (integer; obrigatório) · Mês desejado (1-12).
  - `porto_id` (string; obrigatório) · ID do porto (ex: 'pb01', 'al01').
- **`tabua_mares_listar_estados_costeiros`** — Lista os 17 estados costeiros do Brasil com portos disponíveis para consulta de marés. Use esta tool para descobrir quais estados têm dados de maré disponíveis.
  - sem parâmetros
- **`tabua_mares_listar_portos`** — Lista todos os portos disponíveis em um estado costeiro. Use esta tool para descobrir os portos de um estado antes de consultar a tábua de marés.
  - `estado` (string; obrigatório) · Sigla do estado em minúsculo (ex: pb, rj, sp, sc).
- **`tabua_mares_porto_mais_proximo`** — Encontra o porto mais próximo de uma coordenada dentro de um estado. Use esta tool quando souber o estado e as coordenadas do usuário.
  - `estado` (string; obrigatório) · Sigla do estado (ex: pb, rj, sp).
  - `lat` (number; obrigatório) · Latitude (ex: -7.11509).
  - `lng` (number; obrigatório) · Longitude (ex: -34.864).
- **`tabua_mares_porto_mais_proximo_geral`** — Encontra o porto mais próximo de uma coordenada, independente do estado. Use esta tool quando não souber o estado do usuário, apenas as coordenadas.
  - `lat` (number; obrigatório) · Latitude (ex: -7.11509).
  - `lng` (number; obrigatório) · Longitude (ex: -34.864).
- **`tabua_mares_tabua_mare_por_geolocalizacao`** — Obtém a tábua de marés do porto mais próximo usando coordenadas geográficas. Combina a busca do porto mais próximo com a consulta da tábua de marés em uma única chamada. Ideal quando o usuário informa sua localização.
  - `dias` (string; obrigatório) · Dias no formato '1,2,3' ou '1,5-13' (dias específicos e/ou intervalos).
  - `estado` (string; obrigatório) · Sigla do estado (ex: pb, rj, sp).
  - `lat` (number; obrigatório) · Latitude (ex: -7.11509).
  - `lng` (number; obrigatório) · Longitude (ex: -34.864).
  - `mes` (integer; obrigatório) · Mês desejado (1-12).

## `tce_ce` — 4 ferramenta(s)

TCE-CE: licitações, contratos e empenhos dos municípios cearenses via API de Dados Abertos do SIM (Sistema de Informações Municipais).

- **`tce_ce_buscar_contratos_ce`** — Busca contratos de um município cearense por período. Dados do SIM do TCE-CE. Inclui objeto, valor total, tipo e vigência do contrato.
  - `codigo_municipio` (string; obrigatório) · Código do município (ex: "057" para Fortaleza).
  - `data_contrato` (string; obrigatório) · Data ou intervalo no formato yyyy-mm-dd ou yyyy-mm-dd_yyyy-mm-dd.
  - `deslocamento` (integer; opcional) · padrão `0` · Offset para paginação.
- **`tce_ce_buscar_empenhos_ce`** — Busca notas de empenho de um município cearense. Empenhos são o primeiro estágio da despesa pública. Dados do SIM do TCE-CE.
  - `codigo_municipio` (integer; obrigatório) · Código numérico do município (ex: 57 para Fortaleza).
  - `codigo_orgao` (string; opcional) · padrão `02` · Código do órgão ("01" = Câmara, "02" = Prefeitura).
  - `data_referencia` (integer; obrigatório) · Ano-mês no formato yyyymm (ex: 202401 para jan/2024).
  - `deslocamento` (integer; opcional) · padrão `0` · Offset para paginação.
- **`tce_ce_buscar_licitacoes_ce`** — Busca licitações de um município cearense por período. Dados do SIM (Sistema de Informações Municipais) do TCE-CE. Inclui modalidade, objeto, valor estimado e homologação.
  - `codigo_municipio` (string; obrigatório) · Código do município (ex: "057" para Fortaleza). Use listar_municipios_ce para obter códigos.
  - `data_realizacao` (string; obrigatório) · Data ou intervalo no formato yyyy-mm-dd ou yyyy-mm-dd_yyyy-mm-dd (ex: "2024-01-01_2024-12-31").
- **`tce_ce_listar_municipios_ce`** — Lista os municípios cearenses sob jurisdição do TCE-CE. Retorna código e nome de cada município. O código é usado como parâmetro nas demais consultas.
  - sem parâmetros

## `tce_es` — 4 ferramenta(s)

TCE-ES: licitações, contratos, contratações municipais e obras públicas do Espírito Santo via API de Dados Abertos (dados.es.gov.br).

- **`tce_es_buscar_contratacoes_municipios_es`** — Busca contratações de municípios e órgãos capixabas monitorados pelo TCE-ES. Base do Controle Externo com 127 mil registros cobrindo todo o ES. Inclui modalidade, objeto, unidade gestora e valores estimados.
  - `ano_referencia` (integer; opcional) · Ano de referência, ex: 2024 (opcional).
  - `deslocamento` (integer; opcional) · padrão `0` · Offset para paginação (default: 0).
  - `esfera` (string; opcional) · Esfera administrativa, ex: "Municipal", "Estadual" (opcional).
  - `q` (string; opcional) · Texto livre (objeto, unidade gestora, etc.) (opcional).
- **`tce_es_buscar_contratos_es`** — Busca contratos celebrados pelo TCE-ES (Tribunal de Contas do Espírito Santo). Dados do portal de Aquisições do TCE-ES via dados.es.gov.br. Inclui fornecedor, objeto, vigência e valores.
  - `ano` (integer; opcional) · Filtro por ano do contrato, ex: 2024 (opcional).
  - `deslocamento` (integer; opcional) · padrão `0` · Offset para paginação (default: 0).
  - `q` (string; opcional) · Texto livre para busca no objeto/fornecedor (opcional).
- **`tce_es_buscar_licitacoes_es`** — Busca licitações do próprio TCE-ES (Tribunal de Contas do Espírito Santo). Dados do portal de Aquisições do TCE-ES via dados.es.gov.br. Inclui modalidade, objeto, valores de referência e homologado.
  - `ano` (integer; opcional) · Filtro por ano do edital, ex: 2024 (opcional).
  - `deslocamento` (integer; opcional) · padrão `0` · Offset para paginação (default: 0).
  - `q` (string; opcional) · Texto livre para busca no objeto da licitação (opcional).
  - `situacao` (string; opcional) · Filtro por situação, ex: "Homologado", "Em Andamento" (opcional).
- **`tce_es_buscar_obras_es`** — Busca obras públicas cadastradas no TCE-ES. Base de Obras Públicas do Controle Externo do TCE-ES. Inclui empresa contratada, valor inicial e situação da obra.
  - `deslocamento` (integer; opcional) · padrão `0` · Offset para paginação (default: 0).
  - `q` (string; opcional) · Texto livre (empresa, município, objeto) (opcional).
  - `situacao` (string; opcional) · Filtro por situação da obra (opcional).

## `tce_pa` — 4 ferramenta(s)

TCE-PA: Diário Oficial, sessões plenárias, jurisprudência (acórdãos, resoluções, portarias, prejulgados) e conteúdo informativo do Tribunal de Contas do Estado do Pará via API de Dados Abertos e Pesquisa Integrada.

- **`tce_pa_buscar_conteudo_pa`** — Busca conteúdo informativo do TCE-PA via Pesquisa Integrada. Pesquisa notícias, acervo bibliográfico, ações educacionais, canal YouTube e banco de imagens do TCE-PA.
  - `ano` (integer; opcional) · Filtro por ano (opcional).
  - `base` (string; opcional) · padrão `noticias` · Base de dados — "noticias", "acervo", "educacao", "youtube", "imagens".
  - `mes` (integer; opcional) · Filtro por mês 1-12 (opcional, busca textual aproximada).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1, 20 resultados/página).
  - `query` (string; opcional) · padrão `` · Texto de busca (opcional).
- **`tce_pa_buscar_diario_oficial_pa`** — Busca publicações no Diário Oficial do TCE-PA. Pesquisa atos publicados no Diário Oficial do Tribunal de Contas do Estado do Pará. Os dados estão disponíveis a partir de 2018.
  - `ano` (integer; opcional) · padrão `2018` · Ano da publicação (padrão: 2018, mínimo: 2018).
  - `mes` (integer; opcional) · Mês (1-12, opcional).
  - `numero_publicacao` (integer; opcional) · Número específico da publicação (opcional).
  - `tipo_ato` (string; opcional) · Tipo de ato para filtrar (opcional). Valores válidos: "Atos de Pessoal para Fins de Registro", "Atos e Normas", "Contratos", "Convênios e Instrumentos Congêneres", "Licitações", "Outros Atos de Pessoal".
- **`tce_pa_buscar_jurisprudencia_pa`** — Busca jurisprudência e normas do TCE-PA via Pesquisa Integrada. Pesquisa acórdãos, resoluções, portarias, atos, prejulgados e informativos do Tribunal de Contas do Estado do Pará.
  - `ano` (integer; opcional) · Filtro por ano (opcional).
  - `base` (string; opcional) · padrão `acordaos` · Base de dados — "acordaos", "acordaos-virtual", "resolucoes", "portarias", "atos", "informativos", "prejulgados".
  - `mes` (integer; opcional) · Filtro por mês 1-12 (opcional, busca textual aproximada).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1, 20 resultados/página).
  - `query` (string; opcional) · padrão `` · Texto de busca (opcional).
- **`tce_pa_buscar_sessoes_plenarias_pa`** — Busca sessões plenárias do TCE-PA via Pesquisa Integrada. Pesquisa sessões plenárias, pautas, atas/extratos ou vídeos do Tribunal de Contas do Estado do Pará.
  - `ano` (integer; opcional) · Filtro por ano (opcional).
  - `mes` (integer; opcional) · Filtro por mês 1-12 (opcional, busca textual aproximada).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1, 20 resultados/página).
  - `query` (string; opcional) · padrão `` · Texto de busca (opcional).
  - `tipo` (string; opcional) · padrão `sessoes` · Tipo de dado — "sessoes", "pautas", "atas" ou "videos".

## `tce_pe` — 5 ferramenta(s)

TCE-PE: licitações, contratos, despesas e fornecedores dos municípios e órgãos estaduais de Pernambuco via API SAGRES/LICON.

- **`tce_pe_buscar_contratos_pe`** — Busca contratos de Pernambuco registrados no TCE-PE. Dados do sistema LICON do TCE-PE. Inclui objeto, valor, fornecedor e unidade gestora.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `cpf_cnpj` (string; opcional) · Filtrar por CPF/CNPJ do fornecedor.
  - `municipio` (string; opcional) · Filtrar por município (ex: "Recife").
- **`tce_pe_buscar_despesas_pe`** — Busca despesas municipais de Pernambuco registradas no TCE-PE. Dados de execução orçamentária do sistema SAGRES do TCE-PE. Inclui empenhos com valores empenhados, liquidados e pagos.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `codigo_municipio` (string; opcional) · Código SAGRES do município.
  - `mes` (integer; opcional) · Mês de referência (1-12). Se omitido, retorna o ano todo.
  - `municipio` (string; opcional) · Filtrar por nome do município.
- **`tce_pe_buscar_fornecedores_pe`** — Busca fornecedores registrados no TCE-PE. Dados do sistema SAGRES do TCE-PE. Busca parcial por nome ou CPF/CNPJ. Ao menos um filtro é recomendado para evitar resultados excessivos.
  - `cpf_cnpj` (string; opcional) · Busca parcial por CPF/CNPJ.
  - `nome` (string; opcional) · Busca parcial por nome do fornecedor.
- **`tce_pe_buscar_licitacoes_pe`** — Busca licitações de Pernambuco registradas no TCE-PE. Dados do sistema LICON do TCE-PE. Inclui modalidade, objeto, valor estimado e situação da licitação.
  - `ano` (integer; obrigatório) · Ano da licitação (ex: 2024).
  - `modalidade` (string; opcional) · Filtrar por modalidade (ex: "Pregão Eletrônico").
  - `municipio` (string; opcional) · Filtrar por município (ex: "Recife").
- **`tce_pe_buscar_unidades_pe`** — Busca unidades jurisdicionadas do TCE-PE (prefeituras, câmaras, etc.). Dados do sistema SAGRES do TCE-PE. Retorna código e nome das unidades para uso nas demais consultas.
  - `municipio` (string; opcional) · Filtrar por município (ex: "Recife").
  - `natureza` (string; opcional) · padrão `prefeitura` · Tipo de unidade (ex: "prefeitura", "câmara").

## `tce_pi` — 5 ferramenta(s)

TCE-PI: prefeituras, despesas, receitas e órgãos do Piauí via API do Portal da Cidadania do TCE-PI.

- **`tce_pi_buscar_prefeitura_pi`** — Busca prefeituras do Piauí por nome.
  - `nome` (string; obrigatório) · Nome ou parte do nome do município (ex: 'Teresina', 'Picos').
- **`tce_pi_consultar_despesas_pi`** — Consulta despesas de um município do Piauí. Retorna o histórico anual de despesas (empenhada, liquidada, paga). Se o exercício for informado, também detalha por função de governo.
  - `exercicio` (integer; opcional) · Ano do exercício (ex: 2024). Se omitido, retorna histórico.
  - `id_prefeitura` (integer; obrigatório) · ID da prefeitura no TCE-PI (obtido via buscar_prefeitura_pi).
- **`tce_pi_consultar_receitas_pi`** — Consulta receitas de um município do Piauí em determinado exercício. Retorna receitas detalhadas (categoria, origem, valores previstos e arrecadados).
  - `exercicio` (integer; obrigatório) · Ano do exercício (ex: 2024).
  - `id_prefeitura` (integer; obrigatório) · ID da prefeitura no TCE-PI.
- **`tce_pi_listar_orgaos_pi`** — Lista órgãos estaduais do Piauí em determinado exercício. Retorna a lista de órgãos/entidades estaduais registrados no TCE-PI.
  - `exercicio` (integer; obrigatório) · Ano do exercício (ex: 2024).
- **`tce_pi_listar_prefeituras_pi`** — Lista todas as prefeituras (municípios) do estado do Piauí. Retorna nome, código IBGE e links dos 224 municípios piauienses registrados no TCE-PI.
  - sem parâmetros

## `tce_rj` — 7 ferramenta(s)

TCE-RJ: licitações, contratos, compras diretas, obras paralisadas, penalidades, prestação de contas e concessões públicas do Estado e municípios do Rio de Janeiro.

- **`tce_rj_buscar_compras_diretas`** — Busca compras diretas (dispensas e inexigibilidades) no RJ. Compras sem licitação dos municípios fluminenses, incluindo dispensas de licitação e inexigibilidades com fundamentação legal.
  - `ano` (integer; opcional) · Ano de referência.
  - `inicio` (integer; opcional) · padrão `0` · Offset para paginação.
  - `limite` (integer; opcional) · padrão `50` · Quantidade máxima de resultados.
  - `municipio` (string; opcional) · Nome do município em MAIÚSCULAS (ex: "NITEROI").
- **`tce_rj_buscar_concessoes`** — Busca concessões públicas municipais no RJ. PPPs, concessões de transporte, iluminação pública, água e esgoto e demais serviços públicos delegados nos municípios fluminenses.
  - `municipio` (string; opcional) · Nome do município para filtrar (MAIÚSCULAS).
- **`tce_rj_buscar_contratos_municipio`** — Busca contratos municipais no Estado do Rio de Janeiro. Contratos firmados pelos 92 municípios fluminenses com fornecedores, incluindo valores, vigência e objeto contratado.
  - `ano` (integer; opcional) · Ano do contrato (ex: 2024).
  - `inicio` (integer; opcional) · padrão `0` · Offset para paginação.
  - `limite` (integer; opcional) · padrão `50` · Quantidade máxima de resultados.
  - `municipio` (string; opcional) · Nome do município em MAIÚSCULAS (ex: "NITEROI").
- **`tce_rj_buscar_licitacoes`** — Busca licitações municipais no Estado do Rio de Janeiro. Dados de processos licitatórios dos 92 municípios fluminenses, incluindo modalidade, objeto, valor estimado e situação.
  - `ano` (integer; opcional) · Ano de referência (ex: 2024).
  - `inicio` (integer; opcional) · padrão `0` · Offset para paginação.
  - `limite` (integer; opcional) · padrão `50` · Quantidade máxima de resultados.
  - `municipio` (string; opcional) · Nome do município em MAIÚSCULAS (ex: "NITEROI").
- **`tce_rj_buscar_obras_paralisadas`** — Busca obras públicas paralisadas no Estado do Rio de Janeiro. Lista todas as obras paralisadas (estaduais e municipais) com motivo da paralisação, tempo parado, valor do contrato e situação. Dados fundamentais para fiscalização de investimentos públicos.
  - sem parâmetros
- **`tce_rj_buscar_penalidades`** — Busca penalidades e ressarcimentos aplicados pelo TCE-RJ a municípios. Multas e débitos impostos pelo Tribunal de Contas a gestores municipais por irregularidades na gestão pública.
  - `tipo` (string; opcional) · Tipo de penalidade: "multa" ou "debito".
- **`tce_rj_buscar_prestacao_contas`** — Busca prestação de contas dos municípios do RJ. Resultado da análise das contas dos prefeitos pelo TCE-RJ, indicando parecer favorável ou desfavorável.
  - sem parâmetros

## `tce_rn` — 5 ferramenta(s)

TCE-RN: jurisdicionados, licitações, contratos, despesas e receitas do Rio Grande do Norte via API SIAI do TCE-RN.

- **`tce_rn_buscar_contratos_rn`** — Busca contratos de uma unidade no TCE-RN. Dados do Anexo 13 do SIAI. Inclui objeto, valor, contratado e vigência. Use considerar_hierarquia=True para incluir sub-órgãos.
  - `considerar_hierarquia` (boolean; opcional) · padrão `False` · Incluir sub-órgãos (padrão: False).
  - `id_unidade` (integer; obrigatório) · ID da unidade jurisdicionada.
- **`tce_rn_buscar_despesas_rn`** — Busca despesas orçamentárias de uma unidade no TCE-RN. Dados do balanço orçamentário (Anexo 01) com valores de dotação, empenho, liquidação e pagamento por elemento de despesa.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `bimestre` (integer; obrigatório) · Bimestre (1-6).
  - `id_unidade` (integer; obrigatório) · ID da unidade (obtido via listar_jurisdicionados_rn).
- **`tce_rn_buscar_licitacoes_rn`** — Busca licitações públicas de uma unidade no TCE-RN. Dados do Anexo 38 do SIAI. Requer o ID da unidade (obtido via listar_jurisdicionados_rn) e um período de datas.
  - `data_fim` (string; obrigatório) · Data final (formato yyyy-MM-dd, ex: "2024-12-31").
  - `data_inicio` (string; obrigatório) · Data inicial (formato yyyy-MM-dd, ex: "2024-01-01").
  - `id_unidade` (integer; obrigatório) · ID da unidade jurisdicionada.
- **`tce_rn_buscar_receitas_rn`** — Busca receitas orçamentárias de uma unidade no TCE-RN. Dados do balanço orçamentário (Anexo 01) com valores previstos e realizados por natureza de receita.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `bimestre` (integer; obrigatório) · Bimestre (1-6).
  - `id_unidade` (integer; obrigatório) · ID da unidade (obtido via listar_jurisdicionados_rn).
- **`tce_rn_listar_jurisdicionados_rn`** — Lista entidades jurisdicionadas pelo TCE-RN. Dados do sistema SIAI do TCE-RN. Retorna o identificador da unidade, necessário para as demais consultas (despesas, receitas, licitações).
  - sem parâmetros

## `tce_rs` — 5 ferramenta(s)

TCE-RS: índices de educação e saúde, gestão fiscal (LRF) e catálogo de datasets dos municípios do Rio Grande do Sul via portal CKAN do TCE-RS.

- **`tce_rs_buscar_datasets_rs`** — Busca datasets no portal de dados abertos do TCE-RS. O portal CKAN do TCE-RS possui ~69.000 datasets organizados em 16 grupos: despesa, receita, licitacoes, contratos, decisoes, educacao, saude, previdencia, gestao-fiscal, ouvidoria, entre outros.
  - `grupo` (string; opcional) · Filtrar por grupo (ex: "despesa", "licitacoes", "contratos").
  - `limite` (integer; opcional) · padrão `10` · Máximo de resultados (1-50, padrão 10).
  - `query` (string; obrigatório) · Termo de busca (ex: "consolidado 2024", "licitacoes recife").
- **`tce_rs_buscar_gestao_fiscal_rs`** — Busca dados de gestão fiscal (LRF) dos municípios do RS. Dados do TCE-RS sobre a Lei de Responsabilidade Fiscal: receita corrente líquida, despesa com pessoal, dívida consolidada, operações de crédito, e gastos com educação (MDE) e saúde (ASPS).
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `municipio` (string; opcional) · Filtrar por nome do município (busca parcial).
- **`tce_rs_buscar_indices_educacao_rs`** — Busca índices de aplicação em educação dos municípios do RS. Dados do TCE-RS sobre o cumprimento do mínimo constitucional de 25% em Manutenção e Desenvolvimento do Ensino (MDE). Útil para verificar se municípios estão cumprindo a obrigação legal.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `municipio` (string; opcional) · Filtrar por nome do município (busca parcial).
- **`tce_rs_buscar_indices_saude_rs`** — Busca índices de aplicação em saúde dos municípios do RS. Dados do TCE-RS sobre o cumprimento do mínimo constitucional de 15% em Ações e Serviços Públicos de Saúde (ASPS). Útil para verificar se municípios estão cumprindo a obrigação legal.
  - `ano` (integer; obrigatório) · Ano de referência (ex: 2024).
  - `municipio` (string; opcional) · Filtrar por nome do município (busca parcial).
- **`tce_rs_listar_municipios_rs`** — Lista os municípios do Rio Grande do Sul registrados no TCE-RS. Dados de referência do portal de dados abertos do TCE-RS. Retorna código, nome e código IBGE de cada município.
  - sem parâmetros

## `tce_sc` — 2 ferramenta(s)

TCE-SC: municípios e unidades gestoras de Santa Catarina via Portal da Transparência do TCE-SC.

- **`tce_sc_listar_municipios_sc`** — Lista os municípios de Santa Catarina registrados no TCE-SC. Dados de referência do Portal da Transparência do TCE-SC. Retorna código IBGE e nome de cada município.
  - sem parâmetros
- **`tce_sc_listar_unidades_gestoras_sc`** — Lista unidades gestoras de Santa Catarina no TCE-SC. Inclui prefeituras, câmaras, autarquias, consórcios e órgãos estaduais. Pode filtrar por nome do município.
  - `municipio` (string; opcional) · Filtrar por nome do município (busca parcial).

## `tce_sp` — 3 ferramenta(s)

TCE-SP: despesas e receitas dos 645 municípios paulistas, com dados mensais desde 2014 até o exercício atual.

- **`tce_sp_consultar_despesas_sp`** — Consulta despesas de um município paulista em um mês específico. Retorna empenhos, pagamentos e anulações com fornecedor e valor. Dados do sistema Audesp do TCE-SP desde 2014.
  - `exercicio` (integer; obrigatório) · Ano fiscal (2014 a atual, ex: 2025).
  - `mes` (integer; obrigatório) · Mês (1 a 12).
  - `municipio` (string; obrigatório) · Slug do município (ex: "campinas", "sao-paulo"). Use listar_municipios_sp para obter slugs válidos.
- **`tce_sp_consultar_receitas_sp`** — Consulta receitas de um município paulista em um mês específico. Retorna arrecadação por fonte de recurso, alinea e subalinea. Dados do sistema Audesp do TCE-SP desde 2014.
  - `exercicio` (integer; obrigatório) · Ano fiscal (2014 a atual, ex: 2025).
  - `mes` (integer; obrigatório) · Mês (1 a 12).
  - `municipio` (string; obrigatório) · Slug do município (ex: "campinas", "sao-paulo"). Use listar_municipios_sp para obter slugs válidos.
- **`tce_sp_listar_municipios_sp`** — Lista os 645 municípios paulistas sob jurisdição do TCE-SP. Retorna nome completo e slug (usado como parâmetro nas demais tools). Dados estáticos — não muda entre consultas.
  - sem parâmetros

## `tce_to` — 3 ferramenta(s)

TCE-TO: processos, pautas de sessões e busca de pessoas do Tribunal de Contas do Tocantins via API e-Contas.

- **`tce_to_buscar_pessoas_to`** — Busca pessoas com processos no TCE-TO. Pesquisa por nome ou CPF (parcial) no sistema e-Contas. Retorna as pessoas encontradas e seus processos vinculados. Ao menos um filtro (nome ou codigo) é obrigatório.
  - `codigo` (string; opcional) · CPF (busca parcial).
  - `nome` (string; opcional) · Nome da pessoa (busca parcial).
- **`tce_to_consultar_processo_to`** — Consulta detalhes de um processo no TCE-TO. Retorna informações do processo: assunto, entidade de origem, departamento atual, complemento e distribuição.
  - `ano` (integer; obrigatório) · Ano do processo.
  - `numero` (integer; obrigatório) · Número do processo.
- **`tce_to_listar_pautas_to`** — Lista pautas de sessões do TCE-TO. Retorna as pautas mais recentes (sessões ordinárias, virtuais, por videoconferência) das câmaras e do plenário do TCE-TO.
  - `tamanho` (integer; opcional) · padrão `10` · Número de pautas a retornar (padrão: 10).

## `tcu` — 9 ferramenta(s)

Dados do TCU: acórdãos, inabilitados, inidôneos, certidões, débitos e contratos

- **`tcu_calcular_debito`** — Calcula débito atualizado com correção monetária pela variação SELIC. Usa a calculadora pública do TCU para atualizar valores de débitos com correção monetária e juros de mora.
  - `aplica_juros` (boolean; opcional) · padrão `True` · Se deve aplicar juros de mora (padrão: True).
  - `data_atualizacao` (string; obrigatório) · Data para atualização do valor (DD/MM/AAAA).
  - `data_fato` (string; obrigatório) · Data do fato gerador do débito (DD/MM/AAAA).
  - `valor_original` (number; obrigatório) · Valor original do débito em reais.
- **`tcu_consultar_acordaos`** — Consulta acórdãos (decisões colegiadas) do TCU. Acórdãos são decisões dos colegiados do TCU (Plenário, 1ª e 2ª Câmaras). Retorna título, relator, colegiado, data da sessão e sumário. Aceita filtros opcionais para refinar a busca. Quando filtros são usados, busca um lote maior da API e filtra…
  - `ano` (string; opcional) · Filtrar por ano do acórdão (ex: '2026').
  - `busca` (string; opcional) · Busca textual no sumário e título (case-insensitive, busca parcial).
  - `colegiado` (string; opcional) · Filtrar por colegiado ('Plenário', '1ª Câmara' ou '2ª Câmara').
  - `inicio` (integer; opcional) · padrão `0` · Índice inicial para paginação (padrão: 0).
  - `quantidade` (integer; opcional) · padrão `10` · Quantidade de acórdãos a exibir (padrão: 10).
  - `relator` (string; opcional) · Filtrar por nome do relator (case-insensitive, busca parcial).
- **`tcu_consultar_cadirreg`** — Consulta pessoa no CADIRREG — Cadastro de Responsáveis com Contas Irregulares. Verifica se uma pessoa (por CPF) possui contas julgadas irregulares pelo TCU. Retorna vazio se o CPF não constar no cadastro.
  - `cpf` (string; obrigatório) · CPF da pessoa (somente números, sem formatação).
- **`tcu_consultar_certidoes`** — Consulta certidões consolidadas de pessoa jurídica junto ao TCU, CNJ e CGU. Verifica a situação de uma empresa em 4 cadastros simultaneamente: - TCU: Licitantes Inidôneos - CNJ: CNIA (Condenações Cíveis por Improbidade) - CGU: CEIS (Empresas Inidôneas e Suspensas) - CGU: CNEP (Empresas Punidas)
  - `cnpj` (string; obrigatório) · CNPJ da empresa (somente números, sem formatação).
- **`tcu_consultar_inabilitados`** — Consulta pessoas inabilitadas para exercer cargo/função pública pelo TCU. Inabilitados são pessoas que foram proibidas pelo TCU de exercer cargo em comissão ou função de confiança na Administração Pública Federal. Pode buscar todos os inabilitados ou filtrar por CPF específico.
  - `cpf` (string; opcional) · CPF (somente números) para buscar pessoa específica. Se omitido, lista todos.
  - `inicio` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
  - `limite` (integer; opcional) · padrão `25` · Quantidade de registros por página (padrão: 25).
- **`tcu_consultar_inidoneos`** — Consulta licitantes declarados inidôneos pelo TCU. Inidôneos são empresas ou pessoas que foram declaradas inidôneas pelo TCU e estão impedidas de participar de licitações na Administração Pública. Pode buscar todos os inidôneos ou filtrar por CPF/CNPJ específico.
  - `cpf_cnpj` (string; opcional) · CPF ou CNPJ (somente números) para buscar. Se omitido, lista todos.
  - `inicio` (integer; opcional) · padrão `0` · Deslocamento para paginação (padrão: 0).
  - `limite` (integer; opcional) · padrão `25` · Quantidade de registros por página (padrão: 25).
- **`tcu_consultar_pautas_sessao`** — Consulta pautas de sessões de julgamento do TCU. Retorna processos pautados para julgamento nos colegiados do TCU (Plenário, 1ª Câmara, 2ª Câmara). A API retorna todos os registros, por isso filtros são recomendados.
  - `colegiado` (string; opcional) · Filtrar por colegiado ('Plenário', '1ª Câmara' ou '2ª Câmara').
  - `limite` (integer; opcional) · padrão `20` · Quantidade máxima de registros a exibir (padrão: 20).
  - `numero_processo` (string; opcional) · Filtrar por número do processo (busca parcial).
  - `relator` (string; opcional) · Filtrar por nome do relator (case-insensitive, busca parcial).
  - `tipo_processo` (string; opcional) · Filtrar por tipo de processo (ex: 'TOMADA DE CONTAS', 'APOSENTADORIA').
- **`tcu_consultar_pedidos_congresso`** — Consulta solicitações e pedidos do Congresso Nacional ao TCU. Inclui requerimentos (REQ) e solicitações de informação (SIT) feitos por parlamentares ao Tribunal de Contas da União.
  - `numero_processo` (string; opcional) · Número do processo TCU para buscar pedido específico.
  - `pagina` (integer; opcional) · padrão `0` · Página dos resultados (padrão: 0).
- **`tcu_consultar_termos_contratuais`** — Consulta termos contratuais (contratos) firmados pelo próprio TCU. Retorna contratos, aditamentos e termos contratuais do tribunal. A API retorna todos os registros (~3800+), por isso é possível filtrar por ano e/ou nome do fornecedor.
  - `ano` (integer; opcional) · Ano do contrato para filtrar (ex: 2025).
  - `fornecedor` (string; opcional) · Parte do nome do fornecedor para filtrar (case-insensitive).
  - `limite` (integer; opcional) · padrão `20` · Quantidade máxima de registros a exibir (padrão: 20).

## `transferegov` — 5 ferramenta(s)

TransfereGov — emendas parlamentares pix (transferências especiais): busca por autor, município, ano e detalhamento.

- **`transferegov_buscar_emenda_por_autor`** — Busca emendas pix por nome do parlamentar autor. Pesquisa emendas parlamentares do tipo transferência especial pelo nome (ou parte do nome) do autor da emenda.
  - `ano` (integer; opcional) · Ano do plano de ação (opcional, ex: 2024).
  - `nome_autor` (string; obrigatório) · Nome ou parte do nome do parlamentar (ex: "Lira").
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transferegov_buscar_emendas_pix`** — Lista transferências especiais (emendas pix) do TransfereGov. Consulta emendas parlamentares do tipo transferência especial (popularmente conhecidas como "emendas pix"), que são repasses diretos da União para estados e municípios sem convênio.
  - `ano` (integer; opcional) · Ano do plano de ação (ex: 2024).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `uf` (string; opcional) · UF do beneficiário (ex: PI, SP).
- **`transferegov_detalhe_emenda`** — Detalha uma emenda pix (transferência especial) por ID do plano de ação. Retorna informações completas de uma transferência especial, incluindo valores de custeio e investimento.
  - `id_plano_acao` (integer; obrigatório) · ID do plano de ação no TransfereGov.
- **`transferegov_emendas_por_municipio`** — Busca emendas pix destinadas a um município específico. Pesquisa transferências especiais (emendas pix) pelo nome do município beneficiário.
  - `ano` (integer; opcional) · Ano do plano de ação (opcional, ex: 2024).
  - `nome_municipio` (string; obrigatório) · Nome ou parte do nome do município (ex: "Teresina").
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transferegov_resumo_emendas_ano`** — Lista emendas pix de um ano para visão geral. Retorna uma visão geral das transferências especiais (emendas pix) realizadas em um determinado ano.
  - `ano` (integer; obrigatório) · Ano do plano de ação (ex: 2024).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).

## `transparencia` — 54 ferramenta(s)

Portal da Transparência: contratos, despesas, servidores, licitações, sanções, imóveis, renúncias fiscais, órgãos, coronavírus, benefícios sociais e mais

- **`transparencia_buscar_acordos_leniencia`** — Busca acordos de leniência (anticorrupção). Consulta acordos firmados com empresas envolvidas em atos ilícitos contra a administração pública (Lei Anticorrupção 12.846/2013).
  - `cnpj` (string; opcional) · CNPJ da empresa (opcional).
  - `nome_empresa` (string; opcional) · Nome da empresa (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_cartoes_pagamento`** — Busca pagamentos com cartão corporativo (suprimento de fundos). Consulta gastos realizados com cartão de pagamento do governo federal, incluindo cartão corporativo e suprimento de fundos.
  - `codigo_orgao` (string; opcional) · Código do órgão (opcional).
  - `cpf_portador` (string; opcional) · CPF do portador do cartão (opcional).
  - `mes_ano_fim` (string; opcional) · Mês/ano de fim no formato MM/AAAA (ex: 12/2024).
  - `mes_ano_inicio` (string; opcional) · Mês/ano de início no formato MM/AAAA (ex: 01/2024).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_contrato_numero`** — Busca contrato federal por número. Localiza um contrato específico pelo seu número.
  - `numero` (string; obrigatório) · Número do contrato.
- **`transparencia_buscar_contratos`** — Busca contratos federais por CPF ou CNPJ do fornecedor. Consulta o Portal da Transparência para listar contratos firmados com o governo federal por um fornecedor específico.
  - `cpf_cnpj` (string; obrigatório) · CPF ou CNPJ do fornecedor (aceita com ou sem formatação).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_contratos_geral`** — Busca geral de contratos federais por órgão e/ou período. Diferente de buscar_contratos (que busca por CPF/CNPJ do fornecedor), esta ferramenta permite buscar contratos por órgão e período.
  - `codigo_orgao` (string; opcional) · Código do órgão (SIAFI).
  - `data_final` (string; opcional) · Data final (DD/MM/AAAA).
  - `data_inicial` (string; opcional) · Data inicial (DD/MM/AAAA).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_contratos_licitacao`** — Busca contratos vinculados a uma licitação. Lista os contratos firmados a partir do processo licitatório.
  - `id_licitacao` (integer; obrigatório) · ID da licitação.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_convenio_numero`** — Busca convênio por número. Localiza um convênio específico pelo seu número.
  - `numero` (string; obrigatório) · Número do convênio.
- **`transparencia_buscar_convenios`** — Busca convênios e transferências voluntárias do governo federal. Consulta convênios celebrados entre órgãos federais e entidades (estados, municípios, ONGs) para repasse de recursos.
  - `convenente` (string; opcional) · Nome ou CNPJ do convenente.
  - `orgao` (string; opcional) · Código do órgão concedente (ex: "26246").
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_documentos_despesa`** ✱ — Busca documentos de despesa por data ou favorecido. Use fase 1 para empenho, 2 para liquidação e 3 para pagamento. Para a busca geral, informe data_emissao em DD/MM/AAAA. Para restringir a um favorecido, informe codigo_favorecido e ano.
  - `ano` (integer; opcional)
  - `codigo_favorecido` (string; opcional)
  - `data_emissao` (string; opcional)
  - `fase` (integer; obrigatório)
  - `gestao` (string; opcional)
  - `pagina` (integer; opcional) · padrão `1`
  - `unidade_gestora` (string; opcional)
- **`transparencia_buscar_documentos_emenda`** — Busca documentos relacionados a uma emenda parlamentar. Lista documentos de execução (empenhos, pagamentos) vinculados a uma emenda específica.
  - `codigo_emenda` (string; obrigatório) · Código da emenda parlamentar.
- **`transparencia_buscar_emendas`** — Busca emendas parlamentares por ano e/ou autor. Consulta emendas individuais e de bancada ao orçamento federal.
  - `ano` (integer; opcional) · Ano da emenda (ex: 2024).
  - `nome_autor` (string; opcional) · Nome do parlamentar autor da emenda.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_empenhos_licitacao`** — Busca empenhos vinculados a uma licitação. Lista os documentos de empenho (compromissos de pagamento) gerados a partir da licitação.
  - `id_licitacao` (integer; obrigatório) · ID da licitação.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_empresas_beneficios_fiscais`** — Busca empresas habilitadas a benefícios fiscais ou imunes/isentas. Consulta empresas com tratamento tributário diferenciado.
  - `cnpj` (string; opcional) · CNPJ da empresa (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `tipo` (string; opcional) · padrão `habilitadas` · 'habilitadas' para benefícios fiscais ou 'imunes' para imunes/isentas. Padrão: habilitadas.
- **`transparencia_buscar_imoveis_funcionais`** — Busca imóveis funcionais da União. Consulta a relação de imóveis funcionais do governo federal, que são destinados a uso de servidores em razão do cargo.
  - `cep` (string; opcional) · CEP do imóvel. Opcional.
  - `endereco` (string; opcional) · Trecho do endereço. Opcional.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `regiao` (string; opcional) · Região para filtrar (ex: Centro-Oeste). Opcional.
- **`transparencia_buscar_itens_contratados`** — Busca itens de um contrato federal. Lista materiais/serviços incluídos no contrato.
  - `id_contrato` (integer; obrigatório) · ID do contrato.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_itens_empenho`** — Busca itens de um empenho de despesa. Lista os materiais/serviços empenhados em um documento específico.
  - `codigo_documento` (string; obrigatório) · Código do documento de empenho.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_itens_licitados`** — Busca itens de uma licitação. Lista os materiais/serviços que foram licitados.
  - `id_licitacao` (integer; obrigatório) · ID da licitação.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_licitacao_por_processo`** — Busca licitações por número de processo.
  - `numero_processo` (string; obrigatório) · Número do processo da licitação.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_licitacoes`** — Busca licitações federais por órgão e/ou período. Consulta processos licitatórios do governo federal. Pelo menos um filtro (órgão ou datas) é recomendado.
  - `codigo_orgao` (string; opcional) · Código SIAFI do órgão (ex: "26246" para UFPI).
  - `data_final` (string; opcional) · Data final no formato DD/MM/AAAA.
  - `data_inicial` (string; opcional) · Data inicial no formato DD/MM/AAAA.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_nota_fiscal_chave`** — Busca nota fiscal eletrônica por chave de acesso. Localiza uma nota fiscal específica pela chave de acesso (44 dígitos).
  - `chave` (string; obrigatório) · Chave de acesso da nota fiscal eletrônica.
- **`transparencia_buscar_notas_fiscais`** — Busca notas fiscais eletrônicas vinculadas a gastos federais. Consulta notas fiscais eletrônicas relacionadas a despesas do governo federal.
  - `cnpj_emitente` (string; opcional) · CNPJ do emitente da nota (opcional).
  - `data_emissao_ate` (string; opcional) · Data de emissão final DD/MM/AAAA (opcional).
  - `data_emissao_de` (string; opcional) · Data de emissão inicial DD/MM/AAAA (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_participantes_licitacao`** — Busca participantes de uma licitação. Lista empresas e pessoas que participaram do processo licitatório.
  - `id_licitacao` (integer; obrigatório) · ID da licitação.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_pep`** — Busca Pessoas Expostas Politicamente (PEP). Consulta a base de PEPs do governo federal — pessoas que ocupam ou ocuparam cargos, empregos ou funções públicas relevantes.
  - `cpf` (string; opcional) · CPF da pessoa (opcional se nome fornecido).
  - `nome` (string; opcional) · Nome da pessoa (opcional se CPF fornecido).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_permissionarios_imoveis`** — Busca ocupantes/permissionários de imóveis funcionais. Consulta quem ocupa os imóveis funcionais da União.
  - `codigo_orgao` (string; opcional) · Código do órgão (opcional).
  - `cpf` (string; opcional) · CPF do permissionário (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_remuneracoes_servidores`** ✱ — Consulta remuneração pública pelo CPF ou ID do servidor e mês AAAAMM.
  - `cpf` (string; opcional) · CPF do servidor, quando essa forma de consulta for apropriada.
  - `id_servidor` (integer; opcional) · ID público do servidor no Portal da Transparência.
  - `mes_ano` (integer; obrigatório) · Mês de referência no formato AAAAMM.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados.
- **`transparencia_buscar_renuncias_fiscais`** — Busca renúncias de receita fiscal (gastos tributários). Consulta valores de renúncias fiscais concedidas pelo governo, incluindo isenções, imunidades e benefícios tributários.
  - `cnpj` (string; opcional) · CNPJ da empresa (opcional).
  - `codigo_ibge` (string; opcional) · Código IBGE do município (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `uf` (string; opcional) · Sigla da UF, ex: SP, RJ (opcional).
- **`transparencia_buscar_sancoes`** — Busca sanções em bases federais (CEIS, CNEP, CEPIM, CEAF). Consulta simultânea nas bases de sanções do governo federal. Útil para due diligence, compliance e verificação anticorrupção. Bases disponíveis: - CEIS: Empresas Inidôneas e Suspensas - CNEP: Empresas Punidas (Lei Anticorrupção 12.846) -…
  - `bases` (lista de string; opcional) · Lista de bases (ex: ["ceis", "cnep"]). Padrão: todas.
  - `consulta` (string; obrigatório) · CPF, CNPJ ou nome da pessoa/empresa a pesquisar.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_servidores`** — Busca servidores públicos federais por CPF, nome ou órgão. Consulta a base de servidores do Portal da Transparência. A API exige pelo menos um: CPF, código de órgão de lotação ou código de órgão de exercício. O nome sozinho não é aceito pela API — combine com código de órgão para buscar por nome.
  - `codigo_orgao_exercicio` (string; opcional) · Código SIAPE do órgão de exercício (alternativo ao código de lotação).
  - `codigo_orgao_lotacao` (string; opcional) · Código SIAPE do órgão de lotação (ex: "3" para AGU, "26246" para UFPI). Permite buscar todos os servidores de um órgão.
  - `cpf` (string; opcional) · CPF do servidor (opcional).
  - `nome` (string; opcional) · Nome do servidor (opcional, requer código de órgão junto).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_servidores_por_orgao`** — Busca servidores agregados por órgão. Retorna a quantidade de servidores lotados em cada órgão.
  - `codigo_orgao` (string; obrigatório) · Código SIAPE do órgão.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_termos_aditivos`** — Busca termos aditivos de um contrato federal. Lista alterações contratuais (prorrogações, acréscimos, etc.).
  - `id_contrato` (integer; obrigatório) · ID do contrato.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_unidades_gestoras`** — Busca unidades gestoras de licitações/contratos. Lista as UGs (Unidades Gestoras) que conduzem processos de compra.
  - `codigo_orgao` (string; opcional) · Código do órgão para filtrar (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_buscar_viagens_orgao`** ✱ — Busca viagens federais por órgão e janelas de ida e retorno. Todas as datas devem usar DD/MM/AAAA, conforme os filtros obrigatórios da API.
  - `codigo_orgao` (string; obrigatório)
  - `data_ida_ate` (string; obrigatório)
  - `data_ida_de` (string; obrigatório)
  - `data_retorno_ate` (string; obrigatório)
  - `data_retorno_de` (string; obrigatório)
  - `pagina` (integer; opcional) · padrão `1`
- **`transparencia_consultar_beneficio_social`** — Consulta benefícios sociais (BPC, seguro-desemprego, etc.) por CPF ou NIS. Consulta programas sociais do governo federal além do Bolsa Família, como BPC (Benefício de Prestação Continuada) e seguro-desemprego.
  - `cpf` (string; opcional) · CPF do beneficiário (opcional se NIS fornecido).
  - `mes_ano` (string; opcional) · Mês/ano de referência no formato AAAAMM (ex: 202401).
  - `nis` (string; opcional) · NIS do beneficiário (opcional se CPF fornecido).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_bolsa_familia`** — Consulta dados do Novo Bolsa Família por município ou NIS. Informe código IBGE do município OU NIS do beneficiário. Retorna dados de pagamento do programa de transferência de renda.
  - `codigo_ibge` (string; opcional) · Código IBGE do município (ex: 3550308 para São Paulo).
  - `mes_ano` (string; obrigatório) · Mês/ano de referência no formato AAAAMM (ex: 202401).
  - `nis` (string; opcional) · NIS (Número de Identificação Social) do beneficiário.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_cnpj`** — Consulta sanções e contratos de pessoa jurídica por CNPJ. Mostra informações consolidadas sobre uma empresa junto ao governo federal (contratos, sanções, pendências).
  - `cnpj` (string; obrigatório) · CNPJ da empresa (aceita com ou sem formatação).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_coronavirus_despesas`** — Consulta despesas públicas relacionadas à COVID-19. Dados de execução orçamentária federal para enfrentamento da pandemia de coronavírus.
  - `mes_ano` (string; obrigatório) · Mês/ano no formato AAAAMM (ex: 202003 para março de 2020).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_coronavirus_transferencias`** — Consulta transferências emergenciais relacionadas à COVID-19. Dados de repasses feitos pelo governo federal para enfrentamento da pandemia de coronavírus. ⚠️ Endpoint upstream do Portal da Transparência aparentemente descontinuado — retorna lista vazia (HTTP 200) para todos os períodos testados…
  - `mes_ano` (string; obrigatório) · Mês/ano no formato AAAAMM (ex: 202003 para março de 2020).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_cpf`** — Consulta vínculos e benefícios de uma pessoa física por CPF. Mostra informações consolidadas sobre os vínculos de uma pessoa com o governo federal (servidores, beneficiários, fornecedores).
  - `cpf` (string; obrigatório) · CPF da pessoa (aceita com ou sem formatação).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_despesas`** — Consulta despesas e recursos recebidos por favorecido. Mostra pagamentos realizados pelo governo federal a um favorecido (pessoa física ou jurídica) em um período.
  - `codigo_favorecido` (string; opcional) · CPF ou CNPJ do favorecido (opcional).
  - `mes_ano_fim` (string; obrigatório) · Mês/ano de fim no formato MM/AAAA (ex: 12/2024).
  - `mes_ano_inicio` (string; obrigatório) · Mês/ano de início no formato MM/AAAA (ex: 01/2024).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_despesas_funcional`** ✱ — Consulta despesas por função orçamentária no ano informado.
  - `ano` (integer; obrigatório) · Ano de referência.
  - `codigo_funcao` (string; obrigatório) · Código da função orçamentária (por exemplo, 10 para Saúde).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados.
- **`transparencia_consultar_despesas_orgao`** ✱ — Consulta execução anual de despesas de um órgão federal.
  - `ano` (integer; obrigatório) · Ano de referência obrigatório.
  - `codigo_orgao` (string; obrigatório) · Código SIAFI do órgão.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados.
- **`transparencia_consultar_garantia_safra`** — Consulta garantia-safra (agricultura familiar) por município ou CPF/NIS. A garantia-safra beneficia agricultores familiares que tiveram perda de safra por seca ou excesso de chuvas.
  - `codigo_ibge` (string; opcional) · Código IBGE do município (opcional).
  - `cpf` (string; opcional) · CPF do beneficiário (opcional).
  - `mes_ano` (string; obrigatório) · Mês/ano de referência no formato AAAAMM (ex: 202401).
  - `nis` (string; opcional) · NIS do beneficiário (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_peti`** — Consulta PETI (Erradicação do Trabalho Infantil) por município ou CPF/NIS. O PETI é um programa que combate o trabalho infantil por meio de transferência de renda e ações socioeducativas.
  - `codigo_ibge` (string; opcional) · Código IBGE do município (opcional).
  - `cpf` (string; opcional) · CPF do beneficiário (opcional).
  - `mes_ano` (string; obrigatório) · Mês/ano de referência no formato AAAAMM (ex: 202401).
  - `nis` (string; opcional) · NIS do beneficiário (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_seguro_defeso`** — Consulta seguro-defeso (pescador artesanal) por município ou CPF/NIS. O seguro-defeso é um benefício pago ao pescador profissional artesanal durante o período de proibição da pesca (defeso).
  - `codigo_ibge` (string; opcional) · Código IBGE do município (opcional).
  - `cpf` (string; opcional) · CPF do beneficiário (opcional).
  - `mes_ano` (string; obrigatório) · Mês/ano de referência no formato AAAAMM (ex: 202401).
  - `nis` (string; opcional) · NIS do beneficiário (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_consultar_viagens`** — Consulta viagens a serviço de servidor federal por CPF. Mostra viagens realizadas a serviço, incluindo diárias e passagens.
  - `cpf` (string; obrigatório) · CPF do servidor (aceita com ou sem formatação).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_detalhar_contrato`** — Detalha um contrato federal específico por ID. Retorna informações completas de um contrato, incluindo modalidade, licitação, situação e valores.
  - `id_contrato` (integer; obrigatório) · ID do contrato no Portal da Transparência.
- **`transparencia_detalhar_convenio`** — Detalha um convênio federal por ID. Retorna informações completas de um convênio, incluindo valores, tipo de instrumento e contrapartida.
  - `id_convenio` (integer; obrigatório) · ID do convênio no Portal da Transparência.
- **`transparencia_detalhar_licitacao`** — Detalha uma licitação federal por ID. Retorna informações completas de uma licitação, incluindo modalidade, processo, situação e fornecedor vencedor.
  - `id_licitacao` (integer; obrigatório) · ID da licitação no Portal da Transparência.
- **`transparencia_detalhar_sancao`** — Detalha uma sanção por base e ID. Busca informações completas de uma sanção específica nas bases CEIS, CNEP, CEPIM ou CEAF.
  - `base` (string; obrigatório) · Base de sanções: 'ceis', 'cnep', 'cepim' ou 'ceaf'.
  - `id_sancao` (integer; obrigatório) · ID da sanção na base.
- **`transparencia_detalhar_servidor`** — Detalha um servidor público federal por ID, incluindo remuneração. Retorna informações completas de um servidor, incluindo cargo, função e remuneração bruta e líquida.
  - `id_servidor` (integer; obrigatório) · ID do servidor no Portal da Transparência.
- **`transparencia_detalhar_viagem`** — Detalha uma viagem a serviço por ID. Retorna informações completas de uma viagem, incluindo destino, período, valores de diárias e passagens.
  - `id_viagem` (integer; obrigatório) · ID da viagem no Portal da Transparência.
- **`transparencia_listar_funcoes_cargos`** — Lista funções e cargos de confiança do governo federal. Consulta funções gratificadas e cargos de confiança.
  - `codigo_orgao` (string; opcional) · Código SIAPE do órgão para filtrar (opcional).
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
- **`transparencia_listar_modalidades_licitacao`** — Lista todas as modalidades de licitação disponíveis. Retorna as modalidades cadastradas (concorrência, pregão, etc.).
  - sem parâmetros
- **`transparencia_listar_orgaos`** — Lista órgãos do governo federal cadastrados no SIAPE ou SIAFI. Útil para obter códigos de órgãos necessários em outras consultas.
  - `pagina` (integer; opcional) · padrão `1` · Página de resultados (padrão: 1).
  - `tipo` (string; opcional) · padrão `siape` · 'siape' para sistema de pessoal ou 'siafi' para sistema financeiro. Padrão: siape.

## `tse` — 15 ferramenta(s)

TSE: eleições, candidatos, prestação de contas, cargos eleitorais

- **`tse_anos_eleitorais`** ✱ — Anos ativos no CDN de resultados do TSE e arquivo histórico presidencial consultável.
  - sem parâmetros
- **`tse_apuracao_status`** ✱ — Status da apuração por região, com eleitorado e contagens oficiais do TSE.
  - `ano` (integer; obrigatório)
  - `cargo` (string; obrigatório)
  - `turno` (integer; opcional) · padrão `1`
  - `uf` (string; opcional) · padrão `br`
- **`tse_buscar_candidato`** ✱ — Consulta ficha pública do candidato por SQ_CANDIDATO no arquivo oficial do TSE.
  - `ano` (integer; obrigatório)
  - `candidato_id` (integer; obrigatório)
  - `eleicao_id` (integer; obrigatório)
  - `municipio` (integer; obrigatório)
- **`tse_consultar_prestacao_contas`** ✱ — Consulta contas de campanha; informa bloqueio DivulgaCand e a fonte oficial alternativa.
  - `ano` (integer; obrigatório)
  - `candidato_id` (integer; obrigatório)
  - `cargo` (integer; obrigatório)
  - `eleicao_id` (integer; obrigatório)
  - `municipio` (integer; obrigatório)
- **`tse_listar_candidatos`** ✱ — Lista candidaturas do arquivo oficial do TSE por ano, município/UF e cargo.
  - `ano` (integer; obrigatório) · Ano da eleição: 2022, 2024 ou 2026.
  - `cargo` (integer; obrigatório) · Código do cargo (1 presidente, 3 governador, 5 senador, 6 dep. federal, 7 dep. estadual, 11 prefeito, 13 vereador).
  - `eleicao_id` (integer; obrigatório) · Código do pleito no TSE (veja tse_listar_eleicoes).
  - `municipio` (integer; obrigatório) · Código TSE do município (5 dígitos); para cargos estaduais, qualquer município da UF.
  - `pagina` (integer; opcional) · padrão `1` · Página de 30 candidaturas, em ordem alfabética do nome de urna.
- **`tse_listar_cargos`** ✱ — Lista cargos publicados para o pleito. Aceita o ID DivulgaCand ou código CDN do TSE.
  - `eleicao_id` (integer; obrigatório)
  - `municipio` (integer; obrigatório)
- **`tse_listar_eleicoes`** ✱ — Lista pleitos no CDN ativo do TSE e indica o arquivo histórico de resultados 2022.
  - sem parâmetros
- **`tse_listar_eleicoes_suplementares`** ✱ — Lista eleições suplementares publicadas pelo TSE para o ano e UF informados.
  - `ano` (integer; obrigatório)
  - `uf` (string; obrigatório)
- **`tse_listar_estados_suplementares`** ✱ — Lista UFs com eleição suplementar presente na configuração ativa do TSE.
  - `ano` (integer; obrigatório)
- **`tse_listar_municipios_eleitorais`** ✱ — Lista códigos TSE/IBGE; use municipio para filtrar por nome ou código e manter a resposta curta.
  - `ano` (integer; obrigatório)
  - `municipio` (string; opcional)
  - `turno` (integer; opcional) · padrão `1`
  - `uf` (string; obrigatório)
- **`tse_mapa_resultado_estados`** ✱ — Vencedor mais votado por UF, com contagem de cobertura, lista de estados indisponíveis e fonte oficial.
  - `ano` (integer; obrigatório)
  - `cargo` (string; obrigatório)
  - `turno` (integer; opcional) · padrão `1`
- **`tse_resultado_eleicao`** ✱ — Resultado municipal via CDN oficial; municipio é o código TSE e eleicao_id o código oficial do pleito.
  - `ano` (integer; obrigatório)
  - `cargo` (integer; obrigatório)
  - `eleicao_id` (integer; obrigatório)
  - `municipio` (integer; obrigatório)
- **`tse_resultado_nacional`** ✱ — Resultado nacional oficial do TSE; aceita cargos em linguagem natural, retorna ranking, apuração e fonte. 2022 presidencial usa arquivo histórico oficial.
  - `ano` (integer; obrigatório)
  - `cargo` (string; obrigatório)
  - `turno` (integer; opcional) · padrão `1`
- **`tse_resultado_por_estado`** ✱ — Resultado estadual oficial do TSE; aceita variantes naturais de cargo e retorna votos, percentual e fonte em lista curta.
  - `ano` (integer; obrigatório)
  - `cargo` (string; obrigatório)
  - `turno` (integer; opcional) · padrão `1`
  - `uf` (string; obrigatório)
- **`tse_resultado_por_municipio`** ✱ — Resultado municipal oficial do TSE; cargo aceita variantes naturais e cod_tse é o código eleitoral de cinco dígitos.
  - `ano` (integer; obrigatório)
  - `cargo` (string; obrigatório)
  - `cod_tse` (string; obrigatório)
  - `turno` (integer; opcional) · padrão `1`
  - `uf` (string; obrigatório)

## `tse_bens` — 5 ferramenta(s)

TSE bens declarados 2014-2024 — histórico de patrimônio de candidatos com consulta SQL via DuckDB. Join key: sq_candidato. Opt-in: MCP_BRASIL_DATASETS=tse_bens.

- **`tse_bens_buscar_bens_candidato`** — Lista todos os bens declarados por um candidato.
  - `limite` (integer; opcional) · padrão `100` · Máx. bens (padrão 100, máx 300).
  - `sq_candidato` (string; obrigatório) · ID do candidato (obtido via `buscar_candidatos` do feature tse_candidatos).
- **`tse_bens_info_tse_bens`** — Estado do cache local do dataset TSE bens 2024.
  - sem parâmetros
- **`tse_bens_resumo_patrimonio_partido`** — Patrimônio total declarado por partido num cargo. Requer tse_candidatos ativo.
  - `ano` (integer; opcional) · Ano eleitoral opcional.
  - `cargo` (string; opcional) · padrão `PREFEITO` · Cargo filtrado.
- **`tse_bens_resumo_tipos_bens`** — Distribuição de bens declarados por tipo (imóvel, veículo, etc.).
  - `ano` (integer; opcional) · Ano eleitoral opcional (2014-2024). Default: todos.
  - `top` (integer; opcional) · padrão `20` · Número de tipos no ranking.
- **`tse_bens_top_patrimonios_cargo`** — Ranking dos candidatos com maior patrimônio declarado num cargo. **Requer o dataset tse_candidatos também ativo** — faz join para recuperar nome, partido, UF e município.
  - `ano` (integer; opcional) · Ano eleitoral (2014-2024). Se omitido, usa todos os anos.
  - `cargo` (string; opcional) · padrão `PREFEITO` · Cargo a filtrar (ex: 'PREFEITO', 'DEPUTADO FEDERAL').
  - `limite` (integer; opcional) · padrão `20` · Quantidade de candidatos (padrão 20, máx 100).
  - `uf` (string; opcional) · UF opcional.

## `tse_candidatos` — 8 ferramenta(s)

TSE candidatos 2014-2024 — ~4M candidatos de 6 eleições com consulta SQL via DuckDB. Inclui prefeitos, vereadores, deputados, senadores, governadores e presidente. Filtro por ano disponível. Opt-in: MCP_BRASIL_DATASETS=tse_candidatos.

- **`tse_candidatos_buscar_candidatos`** — Busca candidatos nas eleições 2014-2024 por filtros combinados. Pelo menos um filtro é recomendado. Todos os filtros de texto são case/accent-insensitive. CPF, título eleitoral e e-mail são **mascarados por padrão** — liberação via `MCP_BRASIL_LGPD_ALLOW_PII`.
  - `ano` (integer; opcional) · Ano eleitoral (2014, 2016, 2018, 2020, 2022 ou 2024). Se omitido, inclui todos os anos.
  - `cargo` (string; opcional) · 'PREFEITO', 'VICE-PREFEITO', 'VEREADOR', 'DEPUTADO FEDERAL', 'DEPUTADO ESTADUAL', 'SENADOR', 'GOVERNADOR', 'PRESIDENTE'.
  - `genero` (string; opcional) · 'MASCULINO' / 'FEMININO'.
  - `limite` (integer; opcional) · padrão `30` · Máximo de linhas (padrão 30, máx 200).
  - `municipio` (string; opcional) · Nome do município (NM_UE no TSE = unidade eleitoral).
  - `nome` (string; opcional) · Nome do candidato (urna ou completo, substring).
  - `partido` (string; opcional) · Sigla do partido (ex: 'PT', 'PL', 'MDB').
  - `situacao_turno` (string; opcional) · Resultado — ex: 'ELEITO', 'NÃO ELEITO', 'SUPLENTE'.
  - `uf` (string; opcional) · Sigla UF (ex: 'SP', 'RJ').
- **`tse_candidatos_info_tse_candidatos`** — Estado do cache local do dataset TSE candidatos 2024.
  - sem parâmetros
- **`tse_candidatos_ranking_anual_eleitos`** — Evolução anual de candidatos e eleitos para um cargo (2014-2024). Útil para comparar ciclos eleitorais.
  - `cargo` (string; opcional) · padrão `PREFEITO` · Cargo (ex: 'PREFEITO', 'DEPUTADO FEDERAL', 'SENADOR').
- **`tse_candidatos_refrescar_tse_candidatos`** ✎ — Força re-download do dataset TSE candidatos (ignora TTL).
  - sem parâmetros
- **`tse_candidatos_resumo_cargo_partido`** — Agrega candidatos de um cargo por partido (eleitos vs total).
  - `ano` (integer; opcional) · Filtra por ano eleitoral (2014, 2016, 2018, 2020, 2022, 2024). Se omitido, soma todos os anos disponíveis.
  - `cargo` (string; opcional) · padrão `PREFEITO` · Nome do cargo (ex: 'PREFEITO', 'DEPUTADO FEDERAL').
  - `limite` (integer; opcional) · padrão `20` · Quantidade de partidos no ranking.
- **`tse_candidatos_resumo_perfil_eleitos`** — Perfil demográfico dos eleitos num cargo (gênero, raça, escolaridade).
  - `ano` (integer; opcional) · Ano eleitoral opcional (default: todos).
  - `cargo` (string; opcional) · padrão `PREFEITO` · Nome do cargo.
- **`tse_candidatos_top_municipios_candidatos`** — Top municípios de uma UF por número de candidatos.
  - `ano` (integer; opcional) · Ano eleitoral (opcional — default: todos).
  - `top` (integer; opcional) · padrão `20` · Quantidade (padrão 20).
  - `uf` (string; obrigatório) · Sigla UF.
- **`tse_candidatos_valores_distintos_candidatos`** — Descobre valores reais de uma coluna categórica de candidatos. Use antes de `buscar_candidatos` quando não souber os valores exatos de cargo / partido / grau_instrucao / situação etc.
  - `coluna` (string; obrigatório) · Nome da coluna. Permitidas: sg_uf, ds_cargo, sg_partido, ds_genero, ds_grau_instrucao, ds_estado_civil, ds_cor_raca, ds_ocupacao, ds_situacao_candidatura, ds_sit_tot_turno, ds_eleicao, nm_tipo_eleicao, tp_agremiacao.
  - `top` (integer; opcional) · padrão `30` · Máximo de valores (padrão 30).

## `tse_fefc` — 4 ferramenta(s)

TSE FEFC 2020/2024 — distribuição do Fundo Eleitoral por partido e gênero com consulta SQL via DuckDB. Opt-in: MCP_BRASIL_DATASETS=tse_fefc.

- **`tse_fefc_fefc_por_partido`** — Recebimento do Fundo Eleitoral por partido.
  - `ano` (integer; opcional) · Ano eleitoral (2020 ou 2024). Default: todos.
  - `top` (integer; opcional) · padrão `30` · Máx partidos no ranking (padrão 30).
- **`tse_fefc_fefc_por_partido_genero`** — Distribuição do FEFC por partido x gênero (obrigatoriedade de cota). Lei exige que partidos destinem no mínimo 30% do FEFC a candidatas mulheres. Esta tool expõe quanto efetivamente foi destinado.
  - `ano` (integer; opcional) · padrão `2024` · Ano eleitoral (2020 ou 2024).
- **`tse_fefc_info_tse_fefc`** — Estado do cache local do dataset TSE FEFC.
  - sem parâmetros
- **`tse_fefc_valores_distintos_fefc`** — Valores distintos de uma coluna do dataset FEFC.
  - `coluna` (string; obrigatório) · Nome da coluna (sg_partido, ds_genero, aa_eleicao, etc.).
  - `top` (integer; opcional) · padrão `20` · Máx (padrão 20).

## `tse_redes_sociais` — 4 ferramenta(s)

TSE redes sociais 2018-2024 — Instagram/Facebook/Twitter dos candidatos com consulta SQL via DuckDB. Join com tse_candidatos via sq_candidato. Opt-in: MCP_BRASIL_DATASETS=tse_redes_sociais.

- **`tse_redes_sociais_info_tse_redes_sociais`** — Estado do cache local do dataset TSE redes sociais.
  - sem parâmetros
- **`tse_redes_sociais_redes_do_candidato`** — URLs de redes sociais declaradas por um candidato.
  - `sq_candidato` (string; obrigatório) · ID do candidato.
- **`tse_redes_sociais_redes_por_partido`** — Distribuição de redes sociais usadas por candidatos de um partido.
  - `ano` (integer; opcional) · Ano eleitoral opcional (2018, 2020, 2022, 2024).
  - `limite` (integer; opcional) · padrão `50` · Máx linhas no detalhe.
  - `partido` (string; obrigatório) · Sigla.
- **`tse_redes_sociais_top_redes_por_ano`** — Contagem total de URLs por plataforma num ano eleitoral.
  - `ano` (integer; obrigatório) · Ano eleitoral.

## `tse_votacao` — 6 ferramenta(s)

TSE votação por candidato x município x zona (2014-2024) com consulta SQL via DuckDB. Tools: votos_candidato, top_votados_ano, ranking_municipio, evolucao_partido_ano. Opt-in: MCP_BRASIL_DATASETS=tse_votacao (~1.6GB, 5-10min primeira carga).

- **`tse_votacao_evolucao_partido`** — Evolução histórica de votos de um partido por cargo.
  - `cargo` (string; opcional) · padrão `DEPUTADO FEDERAL` · Cargo comparável cross-year (ex: 'DEPUTADO FEDERAL', 'PREFEITO').
  - `partido` (string; obrigatório) · Sigla (ex: 'PT', 'PL', 'MDB').
- **`tse_votacao_info_tse_votacao`** — Estado do cache local do dataset TSE votação.
  - sem parâmetros
- **`tse_votacao_ranking_municipio`** — Ranking de candidatos num município específico.
  - `ano` (integer; opcional) · Ano eleitoral (default: todos).
  - `cargo` (string; opcional) · padrão `PREFEITO` · Cargo (default PREFEITO).
  - `limite` (integer; opcional) · padrão `15` · Máx candidatos (padrão 15).
  - `municipio` (string; obrigatório) · Nome do município.
  - `uf` (string; obrigatório) · UF (obrigatório para desambiguar).
- **`tse_votacao_soma_votos_uf`** — Votos totais por UF num cargo e ano.
  - `ano` (integer; obrigatório) · Ano eleitoral (obrigatório).
  - `cargo` (string; opcional) · padrão `DEPUTADO FEDERAL` · Cargo (default DEPUTADO FEDERAL).
- **`tse_votacao_top_votados_cargo`** ✱ — Ranking por candidato; BR equivale a nacional e o turno é sempre explícito.
  - `ano` (integer; opcional)
  - `cargo` (string; opcional) · padrão `PRESIDENTE`
  - `limite` (integer; opcional) · padrão `20`
  - `turno` (integer; opcional) · padrão `1`
  - `uf` (string; opcional)
- **`tse_votacao_votos_candidato`** — Retorna os votos recebidos por um candidato em todos os municípios.
  - `sq_candidato` (string; obrigatório) · ID do candidato (sq_candidato de tse_candidatos).

## Ferramentas do servidor raiz — 9

- **`defesa_civil_consultar_desastres_s2id`** — Resume dados informados de desastres no S2ID por período, UF, município e tipologia. Por padrão, usa os cinco anos mais recentes da base (2021–2025). Não consulta alertas vigentes nem substitui comunicados oficiais de emergência.
  - `ano_fim` (integer; opcional)
  - `ano_inicio` (integer; opcional)
  - `desastre` (string; opcional)
  - `municipio` (string; opcional)
  - `uf` (string; opcional)
- **`executar_lote`** — Executa múltiplas tools em uma única chamada, em paralelo. Use esta tool para evitar chamadas sequenciais quando precisar de dados de várias fontes ou de vários anos/parâmetros ao mesmo tempo. Cada consulta deve ter o nome completo da tool (com namespace, ex: "camara_buscar_proposicao") e seus…
  - `consultas` (lista de object; obrigatório) · Lista de consultas. Cada item é um objeto com: - "tool": nome completo da tool (ex: "camara_despesas_deputado") - "args": objeto com os argumentos da tool Exemplo: [ {"tool": "camara_despesas_deputado", "args": {"deputado_id": 204554, "ano": 2024}}, {"tool": "camara_despesas_deputado", "args": {"deputado_id": 204554, "ano": 2023}} ]
- **`listar_datasets_disponiveis`** — Lista os datasets locais (ADR-004) disponíveis e seu estado de cache. Features em ``datasets/`` dependem de cache local em DuckDB e só aparecem quando listadas em ``MCP_BRASIL_DATASETS``. Esta tool reporta **todos** os datasets registrados no projeto (ativos e inativos), com tamanho aproximado,…
  - sem parâmetros
- **`listar_features`** — Lista todas as features (APIs) disponíveis no mcp-brasil. Use esta tool para saber quais APIs governamentais estão conectadas e quais tools cada uma oferece.
  - sem parâmetros
- **`pix_contestacoes_fraudes_med`** — Contestações de Pix e devoluções pelo MED (Mecanismo Especial de Devolução), por mês. Trata de suspeitas registradas no MED, não de uma lista de fraudes confirmadas.
  - `ano` (integer; opcional) · Ano (2020 em diante). Informe junto com mes.
  - `mes` (integer; opcional) · Mês 1–12. Informe junto com ano; sem ambos, usa o mês mais recente publicado.
  - `top` (integer; opcional) · padrão `12` · Meses a listar (1 a 60), do mais recente para o mais antigo.
- **`pix_estatisticas_nacionais`** — Estatísticas nacionais agregadas do Pix por perfil (PF/PJ), região, idade, forma de iniciação, natureza e finalidade.
  - `ano` (integer; opcional) · Ano (2020 em diante). Informe junto com mes.
  - `faixa_etaria_pagador` (string; opcional) · Faixa etária do pagador, como publicada pelo BCB.
  - `faixa_etaria_recebedor` (string; opcional) · Faixa etária do recebedor, como publicada pelo BCB.
  - `finalidade` (string; opcional) · Finalidade, como publicada pelo BCB.
  - `forma_iniciacao` (string; opcional) · Forma de iniciação (ex.: chave, QR code), como publicada pelo BCB.
  - `mes` (integer; opcional) · Mês 1–12. Informe junto com ano; sem ambos, usa o mês mais recente publicado.
  - `natureza` (string; opcional) · Natureza (ex.: P2P, P2B), como publicada pelo BCB.
  - `pagador` (string; opcional) · PF ou PJ.
  - `recebedor` (string; opcional) · PF ou PJ.
  - `regiao_pagador` (string; opcional) · Região do pagador, como publicada pelo BCB.
  - `regiao_recebedor` (string; opcional) · Região do recebedor, como publicada pelo BCB.
  - `top` (integer; opcional) · padrão `10` · Máximo de combinações (1 a 50).
- **`pix_transacoes_por_municipio`** — Totais mensais do Pix por município, estado ou região: valores e quantidades pagas e recebidas por PF e PJ. Dados agregados; não contém transações individuais nem identifica usuários.
  - `ano` (integer; opcional) · Ano (2020 em diante). Informe junto com mes.
  - `estado` (string; opcional) · UF (ex.: SP), código IBGE (35) ou nome do estado.
  - `mes` (integer; opcional) · Mês 1–12. Informe junto com ano; sem ambos, usa o mês mais recente publicado.
  - `municipio` (string; opcional) · Nome (parcial) ou código IBGE de 7 dígitos.
  - `regiao` (string; opcional) · Sigla (N, NE, SE, S, CO) ou nome da região.
  - `top` (integer; opcional) · padrão `10` · Máximo de municípios (1 a 50).
- **`planejar_consulta`** — Cria um plano de execução para consultas complexas. Analisa a pergunta, identifica quais tools usar, em que ordem, e quais etapas dependem de outras. Útil para consultas que precisam de múltiplas chamadas combinadas.
  - `query` (string; obrigatório) · Pergunta em linguagem natural (ex: "compare os gastos do deputado X com a média").
- **`recomendar_tools`** — Recomenda tools relevantes a partir de uma pergunta em linguagem natural. Usa IA para entender sua intenção e sugerir as tools mais adequadas do mcp-brasil, explicando quando e como usar cada uma.
  - `query` (string; obrigatório) · Pergunta ou descrição do que você precisa (ex: "quero dados sobre gastos do governo federal").
