# TOOLS.md — Hermes + MCP Brasil

Política de uso do serviço MCP Brasil (`mcp-brasil`, `http://mcp-brasil:8061/mcp`, 549 ferramentas na configuração atual) e índice de intenção para `tool_search`. `tool_describe` é a autoridade para a chamada atual. O catálogo completo, gerado a partir do `tools/list`, fica em `docs/mcp-brasil/CATALOGO.md`; o diário de testes ao vivo, em `docs/mcp-brasil/VALIDACAO.md`.

## Uso natural no chat

Interprete o pedido em linguagem natural, localize a ferramenta com `tool_search`, leia seu contrato com `tool_describe` e faça a consulta sem exigir comandos internos do usuário. Pergunte somente filtros obrigatórios ausentes. Use apenas dados retornados; não infira campos ausentes.

### Respostas MCP no Telegram
Vá direto ao dado pedido; omita rótulos internos como “Modo research”, “conclusão”, etapas do agente e diagnóstico do endpoint. Não repita JSON, stack trace, nomes internos de ferramentas ou erros HTTP: diga que a consulta está temporariamente indisponível e ofereça a fonte oficial. Mostre período e local quando forem relevantes. Inclua fonte primária como link clicável; se a ferramenta não fornecer URL, use o endereço oficial listado neste catálogo. O Telegram não tem tabela nativa: converta tabelas Markdown em bullets/linhas curtas, priorize até 3 colunas e limite a 10 resultados; não envie tabelas largas nem arquivo JSON da API como link. Emojis só quando ajudarem a identificar o assunto, no máximo um no cabeçalho.

### Consultas estruturadas e fontes: MCP Brasil + SearXNG

Para dados públicos estruturados do Brasil, use MCP Brasil: `tool_search` → `tool_describe` → `tool_call`, respeitando exatamente os parâmetros do schema vivo e indicando data/período e filtros usados. Para descoberta de páginas e contexto externo, use SearXNG via `web_search`; extraia páginas relevantes com `web_extract` antes de atribuir fatos ao conteúdo integral. SearXNG é somente busca. Não trate snippets como conteúdo verificado, não improvise nomes de filtros nem URLs, não confunda indisponibilidade da API com zero resultados e registre agência/ferramenta quando o MCP não devolver URL de fonte. Cruze o resultado estruturado com fonte primária quando necessário e apresente lacunas, divergências e data de referência.

### INSS e FGTS
Esta instalação não anuncia ferramentas dedicadas para consulta pessoal de INSS ou FGTS. Para **estatísticas/datasets públicos do INSS**, pesquise o catálogo com `dados_gov_br_buscar_conjuntos` usando organização “Instituto Nacional do Seguro Social” e tema/período, depois detalhe os recursos retornados; use o portal oficial [Dados Abertos do INSS](https://dadosabertos.inss.gov.br/). `transparencia_consultar_beneficio_social` não é consulta ao extrato/benefício previdenciário do INSS: exige CPF ou NIS e busca registros de benefícios sociais. Não solicite nem passe esses identificadores sem pedido explícito para consulta pessoal.

Para **jurisprudência trabalhista sobre FGTS**, use `jurisprudencia_buscar_jurisprudencia_tst` com tema e filtros `pagina`/`tamanho`; responda com processo, órgão, relator, data, ementa curta e fonte. Para números públicos consolidados do FGTS, use `web_search` em `fgts.gov.br` e cite a página [Números do FGTS](https://www.fgts.gov.br/Paginas/transparencia-prestacao-contas/passivo-fgts.aspx). Não afirme que há uma ferramenta para consultar saldo/extrato individual: dados da conta vinculada são pessoais e devem ser acessados pelo titular nos canais oficiais da CAIXA/FGTS.

### Saúde/SUS: rotas e resposta no Telegram
Para estabelecimentos, use `saude_buscar_estabelecimentos`; códigos municipais de sete dígitos (IBGE) são normalizados para o código de seis dígitos usado no CNES. `saude_buscar_urgencias` requer município ou UF e inclui apenas tipos CNES 42, 73 e 76; resultado vazio significa que o cadastro não retornou unidade com esses filtros, não que inexista atendimento. `saude_resumo_rede_municipal` informa estabelecimentos ativos por tipo e não estima leitos/profissionais municipais a partir de páginas nacionais. `saude_consultar_leitos` não tem filtro municipal: identifique como consulta geral/nacional se o usuário não limitar a pergunta.

No BPS, use `bps_buscar_catmat_bps` com código CATMAT, ou `bps_consultar_precos_saude` com `codigo_catmat` ou `cnpj_instituicao`; a API exige um desses filtros e pagina com `limite`/`offset` traduzidos para página. `bps_buscar_medicamento_bps` aceita `codigo_catmat`; a busca textual só é automática quando o catálogo CATMAT resolver o nome. Se não resolver, peça o código ou use `compras_dadosabertos_buscar_material_catmat` para identificar o item — não deduza código. Valores BPS devem aparecer como lista curta com descrição, CATMAT, preço, data, local e fonte, nunca JSON ou tabela larga.

OpenDataSUS (SRAG e vacinação) e a API de estatísticas PNI podem retornar erro de conexão/JSON; nesse caso informe indisponibilidade temporária com o link do [Portal de Dados Abertos do SUS](https://dadosabertos.saude.gov.br/), sem converter erro em zero. Para Farmácia Popular, `farmacia_popular_buscar_farmacias` consulta a planilha oficial de participantes do Ministério da Saúde, não o tipo de estabelecimento CNES; informe o período/atualização da lista e nunca confunda UBS com participante. Respostas do Telegram devem priorizar dado, período/local e fonte em bullets compactos; use no máximo dez itens e nenhum preâmbulo operacional.

Se SearXNG retornar zero resultados, tente uma única reformulação mais ampla (remova operadores de domínio/filtros muito específicos) e, para dados governamentais estruturados, continue pela ferramenta MCP Brasil adequada. Não apresente resultado vazio como evidência de inexistência do dado. Use filtro de atualidade/categoria jornalística apenas quando o pedido explicitar notícias ou janela de tempo.

### Pesquisa jurídica e legislação

Distinga **lei vigente** de **projeto de lei** e de **jurisprudência**. `camara_buscar_proposicao` e `senado_buscar_materia` consultam proposições/processos legislativos; seus resultados não provam que o texto foi aprovado, sancionado ou está vigente. Para o Senado, use o serviço atual `/processo` e exponha situação e fonte oficial. Para leis federais já publicadas, a consulta de texto vigente não está coberta por uma ferramenta MCP Brasil específica nesta instalação: pesquise no Portal da Legislação/Planalto via `web_search` com domínio oficial e abra a fonte com `web_extract`. Para decisões, use `jurisprudencia_*`; resultado vazio dessas ferramentas upstream deve ser tratado como inconclusivo quando o serviço estiver indisponível. No Telegram, responda com identificação da norma/proposição, situação ou vigência, resumo curto e link oficial; evite tabelas largas e JSON.

Para despesas de deputado, use `camara_despesas_deputado` com o ID oficial retornado por `camara_listar_deputados`, e inclua ano/mês quando solicitados. Para despesas de senador, use `senado_despesas_senador` com o código vindo de `senado_listar_senadores`; omitir o ano consulta o exercício mais recente. O relatório do Senado agrupa CEAPS, gastos fora da cota, benefícios e pessoal. Diferencie essas categorias e não misture totais de exercícios diferentes.

Responda em português e comece pelo dado solicitado. Em consultas simples, use apenas valor, período e link oficial; omita rótulos de modo, introduções, repetição da pergunta e detalhes internos. Em consultas complexas, use título curto e blocos compactos. Link somente para URL primária devolvida literalmente pela ferramenta ou verificada neste contexto; nunca reconstrua nem adivinhe URLs. Se não houver URL verificável, cite o órgão e diga que o link direto não foi retornado. Não envie JSON bruto, tabelas largas ou listas não filtradas. Para dados numéricos públicos, consulte a fonte primária novamente a cada pedido; não reutilize como fato uma resposta anterior ou um número da memória. Se a consulta falhar, omita o número e diga em uma frase que não foi possível verificá-lo; nunca o chame de confirmado nem revele nomes internos de tools, stack traces ou diagnósticos operacionais.

Prefira consultas específicas de leitura. Use lote apenas para consultas independentes pequenas. Não repita chamadas em loop nem execute ações externas sem intenção explícita e parâmetros suficientes.

### Shodan (MCP `shodan`)

54 ferramentas `mcp__shodan__*`. Cinco ficam sempre visíveis; chame direto, sem `tool_search`:
- `mcp__shodan__count`: QUANTOS hosts e ranking (grátis). Ex.: `{"query": "product:OpenSSH country:BR", "facets": "org:5"}`.
- `mcp__shodan__search`: lista hosts (IP, porta, org, produto, vulns). Ex.: `{"query": "port:3389 country:BR", "limit": 5}`.
- `mcp__shodan__host`: tudo sobre UM IP (`{"ip": "8.8.8.8"}`, grátis).
- `mcp__shodan__domain`: subdomínios e DNS de um domínio.
- `mcp__shodan__cve`: uma CVE (`{"cve_id": "CVE-2021-44228"}`, grátis).

Busca: filtros separados por espaço, código de país ISO (`country:BR`), sem AND/OR; alternativas com vírgula (`port:22,2222`). Para o resto (ssl, dns_*, cve_list, alert_*, notifier_*, scan_*, account_plan, trends_*) use `tool_search` com `queries: ["shodan <assunto>"]` e chame pelo nome exato devolvido. As skills `shodan` (mapa) e `shodan-busca`, `shodan-host-dns`, `shodan-vulnerabilidades`, `shodan-monitoramento`, `shodan-scan`, `shodan-conta` detalham cada grupo. "Fazer um scan com o Shodan" sem alvo próprio = `count`/`search`/`host`, que só leem o índice. Ações que alteram a conta ou tocam alvos (scan, alertas, notificadores) pedem aprovação; `scan_request` só com alvo do usuário ou autorização por escrito confirmada por ele, nunca preencha `authorized=true` por conta própria.

## Ferramentas Hermes no Telegram

### Ativas

Tool names atualmente expostos: `browser_cdp`, `browser_dialog`, `browser_exec`, `browser_vault`, `clarify`, `computer_use`, `cronjob_manage`, `delegate_task`, `execute_code`, `image_generate`, `manage_connections`, `memory`, `patch`, `process_manage`, `read_file`, `search_files`, `session_search`, `skill_manage`, `skill_view`, `skills_list`, `terminal`, `text_to_speech`, `todo_list`, `vision_analyze`, `web_extract`, `web_search`, `write_file`.

### Desativadas

Tool names atualmente não expostos: `kanban_attach`, `kanban_attach_url`, `kanban_attachments`, `kanban_block`, `kanban_comment`, `kanban_complete`, `kanban_create`, `kanban_heartbeat`, `kanban_link`, `kanban_list`, `kanban_request_changes`, `kanban_request_review`, `kanban_show`, `kanban_unblock`, `video_analyze`, `video_generate`, `x_search`, `xai_video_edit`, `xai_video_extend`. Speech-to-Text (`stt`) e A2A não estão habilitados como toolsets nesta configuração.

Fonte: `hermes tools list --platform telegram`. Ferramentas desativadas não devem ser apresentadas como ativas.

## Como ler as respostas do MCP Brasil

As ferramentas devolvem texto pronto, já em bullets compactos com fonte no fim. Alguns formatos fixos têm significado próprio:

- **“Fonte indisponível: <órgão> …”** — a fonte externa falhou (rede, HTTP, tempo esgotado). Não é resultado vazio nem zero: diga que não foi possível consultar agora e ofereça o link oficial que vem na mesma resposta. Não repita a chamada em loop.
- **“Parâmetro inválido: …”** — o argumento enviado não vale para essa ferramenta. Corrija com base no `tool_describe` ou pergunte ao usuário; não insista com o mesmo valor.
- **“A base oficial … está sendo baixada em segundo plano”** — a primeira consulta a uma base grande (S2ID, candidaturas TSE, ANVISA) dispara o download. Avise o usuário e tente de novo depois de alguns minutos.
- **“Exibindo N de M. Próxima página: offset=X”** (ou `pagina=X`) — há mais itens. Para continuar, repita a chamada com esse valor; não peça tudo de uma vez.
- **“[Resposta reduzida …]”** — o texto passou do limite do serviço. Refine filtros (período, UF, município) ou use a paginação.

### Notas por fonte

- **ANVISA:** as consultas cadastrais usam o CSV oficial de medicamentos (`DADOS_ABERTOS_MEDICAMENTOS.csv`), atualizado em segundo plano a cada 24 horas. A busca online do Bulário pode responder HTTP 403, por isso medicamentos, empresas, categorias e situação do registro vêm da base aberta. A base não contém os PDFs das bulas: `anvisa_consultar_bula` encaminha ao Bulário oficial, sem simular resultado. Fonte: [dados abertos da ANVISA](https://dados.anvisa.gov.br/dados/).
- **INPE:** o adaptador consulta os CSVs diários do Programa Queimadas e o WFS atual do TerraBrasilis. Focos aceitam períodos de até 7 dias; DETER usa as camadas públicas da Amazônia e do Cerrado (janela padrão de 12 meses); PRODES agrupa área por bioma, UF e classe (ano padrão: o último ano completo). O WFS PRODES não oferece recorte municipal.
- **Datasets locais (DuckDB):** bases públicas carregadas sob demanda e persistidas no volume de datasets. Leia o schema antes de cada consulta; filtros de categoria devem usar valores devolvidos por `*_valores_distintos_*`. Downloads podem demorar.
- **PF/PRF:** `dpf`/`dprf` usam as páginas oficiais atuais da PF e da PRF quando o CKAN legado do MJSP não responde. Isso dá catálogo e links de arquivos oficiais, não análise dos registros. Cadastros antigos de postos e delegacias do MJSP não devem ser apresentados como atuais.

## Índice de intenção para `tool_search`

Este índice é um guia de roteamento para o modelo; não altera o ranking interno BM25 do Hermes. Busque com termos do domínio **e** do pedido (entidade, local, período e ação), não apenas com o nome da instituição. O índice cobre 549 ferramentas anunciadas pelo serviço MCP, incluindo Dados.gov.br, DataJud, Transparência e 90 ferramentas de datasets locais; a composição e os nomes foram conferidos com `tools/list` ao vivo. Descrições, campos e obrigatoriedade completos vêm do `tool_describe` (cópia gerada em `docs/mcp-brasil/CATALOGO.md`). As palavras de descoberta de cada domínio espelham `search_aliases` do `config.yaml`; ao mudar um, mude o outro (o gerador do catálogo aponta divergências).

**Fluxo padrão:** pedido natural → reduza a intenção a 2–5 termos encontrados no domínio/nome/descrição (por exemplo, `camara despesas deputado`, `tse resultado municipio`, `datajud processo classe`, `aneel dataset solar`) → `tool_search` → `tool_describe` (schema atual) → `tool_call` (somente filtros documentados). Acrescente cidade/UF/período somente se forem necessários para desambiguar. Se não houver resultado, faça uma única reformulação com o nome exato da ferramenta deste índice; não repita o pedido longo com sinônimos livres. Se faltarem campos obrigatórios, pergunte apenas esses campos; quando a consulta precisar de ID, faça primeiro a busca/listagem e depois a consulta de detalhe. Não chame ferramenta apenas por coincidência lexical quando o domínio não corresponder.

**Consultas em múltiplos domínios:** divida em intenções independentes e pesquise cada uma separadamente; combine resultados só depois de identificar fonte e período. Para dados estruturados brasileiros, priorize MCP Brasil; use SearXNG para contexto/páginas e verificação, não como substituto de consulta estruturada.

### ana
**Palavras e frases de descoberta:** ANA, água, hidrologia, chuva, nível de rio, vazão, telemetria, estação, reservatório.
**Ferramentas deste domínio (3):** `ana_buscar_estacoes`, `ana_consultar_telemetria`, `ana_monitorar_reservatorios`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### aneel
**Palavras e frases de descoberta:** ANEEL, energia elétrica, geração, tarifa, usina, solar, dataset de energia.
**Ferramentas deste domínio (4):** `aneel_buscar_datasets_aneel`, `aneel_datasets_chave_aneel`, `aneel_detalhe_dataset_aneel`, `aneel_listar_datasets_aneel`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### antt
**Palavras e frases de descoberta:** ANTT, transporte rodoviário, rodovia, pedágio, acidente, carga, dataset de transporte.
**Ferramentas deste domínio (4):** `antt_buscar_datasets_antt`, `antt_datasets_chave_antt`, `antt_detalhe_dataset_antt`, `antt_listar_datasets_antt`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### anvisa
**Palavras e frases de descoberta:** ANVISA, medicamento, remédio, bula, registro, genérico, princípio ativo, laboratório.
**Ferramentas deste domínio (10):** `anvisa_buscar_genericos`, `anvisa_buscar_medicamento`, `anvisa_buscar_por_categoria`, `anvisa_buscar_por_empresa`, `anvisa_buscar_por_principio_ativo`, `anvisa_consultar_bula`, `anvisa_informacoes_bula`, `anvisa_listar_categorias`, `anvisa_resumo_regulatorio`, `anvisa_verificar_registro`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### atlas
**Palavras e frases de descoberta:** Atlas da Violência, IPEA, homicídio, violência, letalidade, série histórica, mapa por UF município região.
**Ferramentas deste domínio (7):** `atlas_violencia_consultar_serie_violencia`, `atlas_violencia_consultar_valores_por_regiao`, `atlas_violencia_consultar_valores_violencia`, `atlas_violencia_listar_fontes_violencia`, `atlas_violencia_listar_metadados_violencia`, `atlas_violencia_listar_series_tema`, `atlas_violencia_listar_temas_violencia`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### b3
**Palavras e frases de descoberta:** B3, Bovespa, bolsa de valores, ações, cotação, histórico, volume, Ibovespa, ativos, índices, dados de negociação.
**Ferramentas deste domínio (6):** `b3_blue_chips`, `b3_cotacao_ativo`, `b3_cotacoes_multiplas`, `b3_historico_ativo`, `b3_indices_b3`, `b3_top_ativos_volume`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Sem `BRAPI_TOKEN`, a brapi.dev libera apenas os tickers de teste `PETR4`, `VALE3`, `ITUB4` e `MGLU3`; para outros ativos e cotações de índices, configure o token.

### bacen
**Palavras e frases de descoberta:** Banco Central, BACEN, instituições financeiras, câmbio, crédito, SFN, dados bancários.
**Ferramentas deste domínio (9):** `bacen_buscar_serie`, `bacen_calcular_variacao`, `bacen_comparar_series`, `bacen_consultar_serie`, `bacen_expectativas_focus`, `bacen_indicadores_atuais`, `bacen_metadados_serie`, `bacen_series_populares`, `bacen_ultimos_valores`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### bcb
**Palavras e frases de descoberta:** BCB, Banco Central, SGS, séries temporais, Selic, inflação, câmbio, indicadores econômicos.
**Ferramentas deste domínio (8):** `bcb_olinda_focus_anual`, `bcb_olinda_focus_mensal`, `bcb_olinda_focus_selic`, `bcb_olinda_listar_indicadores_focus`, `bcb_olinda_listar_moedas_ptax`, `bcb_olinda_ptax_dolar`, `bcb_olinda_ptax_dolar_periodo`, `bcb_olinda_ptax_moeda`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### bndes
**Palavras e frases de descoberta:** BNDES, financiamento, crédito, desembolso, operações, projetos e dados abertos.
**Ferramentas deste domínio (4):** `bndes_buscar_datasets_bndes`, `bndes_consultar_operacoes_bndes`, `bndes_detalhar_dataset_bndes`, `bndes_listar_instituicoes_bndes`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### bps
**Palavras e frases de descoberta:** BPS, Banco de Preços em Saúde, preço de medicamento, material hospitalar, CATMAT.
**Ferramentas deste domínio (3):** `bps_buscar_catmat_bps`, `bps_buscar_medicamento_bps`, `bps_consultar_precos_saude`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### brasilapi
**Palavras e frases de descoberta:** BrasilAPI, CNPJ, CEP, feriado, banco, município, registro empresarial, consulta cadastral.
**Ferramentas deste domínio (16):** `brasilapi_buscar_ncm`, `brasilapi_buscar_veiculos_fipe`, `brasilapi_consultar_banco`, `brasilapi_consultar_cep`, `brasilapi_consultar_cnpj`, `brasilapi_consultar_cotacao`, `brasilapi_consultar_ddd`, `brasilapi_consultar_feriados`, `brasilapi_consultar_isbn`, `brasilapi_consultar_pix_participantes`, `brasilapi_consultar_registro_br`, `brasilapi_consultar_taxa`, `brasilapi_listar_bancos`, `brasilapi_listar_marcas_fipe`, `brasilapi_listar_moedas`, `brasilapi_listar_tabelas_fipe`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### camara
**Palavras e frases de descoberta:** Câmara dos Deputados, deputado federal, perfil parlamentar, proposição, projeto de lei, tramitação de projeto, PL, PEC, MPV, votação, despesa, gasto parlamentar.
**Ferramentas deste domínio (13):** `camara_agenda_legislativa`, `camara_buscar_comissoes`, `camara_buscar_deputado`, `camara_buscar_proposicao`, `camara_buscar_votacao`, `camara_consultar_gastos`, `camara_consultar_tramitacao`, `camara_despesas_deputado`, `camara_detalhar_proposicao`, `camara_frentes_parlamentares`, `camara_listar_deputados`, `camara_perfil_deputado_completo`, `camara_votos_nominais`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### compras
**Palavras e frases de descoberta:** compras públicas, Compras.gov.br, licitação, pregão, contrato, fornecedor, item, edital, PNCP; empenhos de contrato, faturas/notas fiscais, termos aditivos, apostilamentos, histórico contratual, trabalhadores terceirizados.
**Ferramentas deste domínio (29):** `compras_contratosgovbr_consultar_contrato_id`, `compras_contratosgovbr_consultar_empenhos_contrato`, `compras_contratosgovbr_consultar_faturas_contrato`, `compras_contratosgovbr_consultar_historico_contrato`, `compras_contratosgovbr_consultar_itens_contrato`, `compras_contratosgovbr_consultar_terceirizados_contrato`, `compras_contratosgovbr_listar_contratos_unidade`, `compras_dadosabertos_buscar_contratos`, `compras_dadosabertos_buscar_dispensas`, `compras_dadosabertos_buscar_licitacoes`, `compras_dadosabertos_buscar_material_catmat`, `compras_dadosabertos_buscar_pregoes`, `compras_dadosabertos_buscar_servico_catser`, `compras_dadosabertos_buscar_uasg`, `compras_dadosabertos_consultar_fornecedor`, `compras_pncp_buscar_atas`, `compras_pncp_buscar_atas_atualizadas`, `compras_pncp_buscar_contratacoes`, `compras_pncp_buscar_contratacoes_abertas`, `compras_pncp_buscar_contratacoes_atualizadas`, `compras_pncp_buscar_contratos`, `compras_pncp_buscar_contratos_atualizados`, `compras_pncp_buscar_instrumentos_cobranca`, `compras_pncp_buscar_pca`, `compras_pncp_buscar_pca_atualizacao`, `compras_pncp_buscar_pca_usuario`, `compras_pncp_consultar_contratacao_detalhe`, `compras_pncp_consultar_fornecedor`, `compras_pncp_consultar_orgao`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### denasus
**Palavras e frases de descoberta:** DENASUS, auditoria do SUS, relatório de auditoria, fiscalização, município, estado.
**Ferramentas deste domínio (5):** `denasus_buscar_auditorias`, `denasus_informacoes_sna`, `denasus_listar_planos`, `denasus_listar_relatorios_anuais`, `denasus_verificar_municipio`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### defesa_civil
**Palavras e frases de descoberta:** Defesa Civil, S2ID, desastres registrados, danos humanos, situação de emergência, calamidade pública, município, estado, tipologia de desastre.
**Ferramentas deste domínio (1):** `defesa_civil_consultar_desastres_s2id`.
**Chamada natural:** filtre por período, UF, município e tipo de desastre quando informados. Sem período, usa 2021–2025, os cinco anos mais recentes da base consolidada. A resposta resume registros por município, protocolos, impactos humanos e status no S2ID.
**Escopo:** histórico de dados informados no S2ID, não alertas vigentes. Para risco imediato, encaminhe à página oficial de [Alertas de Desastres do MIDR](https://www.gov.br/mdr/pt-br/assuntos/protecao-e-defesa-civil/alertas-de-desastres-1); não trate dados históricos como aviso atual.

### diario
**Palavras e frases de descoberta:** Diário Oficial da União, DOU, publicação oficial, ato, portaria, decreto, edital, nomeação.
**Ferramentas deste domínio (11):** `diario_oficial_buscar_cidades`, `diario_oficial_buscar_diario_unificado`, `diario_oficial_buscar_diarios`, `diario_oficial_buscar_diarios_regiao`, `diario_oficial_dou_buscar`, `diario_oficial_dou_buscar_avancado`, `diario_oficial_dou_buscar_por_orgao`, `diario_oficial_dou_edicao_do_dia`, `diario_oficial_dou_ler_publicacao`, `diario_oficial_listar_diarios_recentes`, `diario_oficial_listar_territorios`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### executar
**Palavras e frases de descoberta:** executar ferramenta, execução de ferramenta, operação MCP.
**Ferramentas deste domínio (1):** `executar_lote`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### farmacia
**Palavras e frases de descoberta:** Farmácia Popular, medicamentos, assistência farmacêutica, dispensação, estabelecimentos.
**Ferramentas deste domínio (8):** `farmacia_popular_buscar_farmacias`, `farmacia_popular_buscar_por_indicacao`, `farmacia_popular_estatisticas_programa`, `farmacia_popular_farmacia_mais_proxima`, `farmacia_popular_listar_medicamentos`, `farmacia_popular_municipios_atendidos`, `farmacia_popular_verificar_elegibilidade`, `farmacia_popular_verificar_medicamento`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### fnde
**Palavras e frases de descoberta:** FNDE, Fundeb, educação básica, financiamento da educação, repasses, escola.
**Ferramentas deste domínio (4):** `fnde_consultar_fundeb_matriculas`, `fnde_consultar_pnae_alunos`, `fnde_consultar_pnate_transporte`, `fnde_consultar_pnld_livros`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### forum
**Palavras e frases de descoberta:** Fórum, discussões, debates, tópicos, consulta de fórum público.
**Ferramentas deste domínio (4):** `forum_seguranca_buscar_por_tema_seguranca`, `forum_seguranca_buscar_publicacoes_seguranca`, `forum_seguranca_detalhar_publicacao_seguranca`, `forum_seguranca_listar_temas_seguranca`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### governadores
**Palavras e frases de descoberta:** governador, governadores, governo estadual, mandato, perfil de chefe do executivo estadual.
**Ferramentas deste domínio (4):** `governadores_consultar_governador`, `governadores_governadores_por_partido`, `governadores_listar_governadores`, `governadores_resumo_por_partido`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### ibama
**Palavras e frases de descoberta:** IBAMA, meio ambiente, licença, embargo, infração ambiental, autuação, área protegida.
**Ferramentas deste domínio (4):** `ibama_buscar_datasets_ibama`, `ibama_datasets_chave_ibama`, `ibama_detalhe_dataset_ibama`, `ibama_listar_datasets_ibama`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### ibge
**Palavras e frases de descoberta:** IBGE, população, censo, cidades, município, território, indicadores sociais, estatística oficial.
**Ferramentas deste domínio (9):** `ibge_buscar_cnae`, `ibge_buscar_municipios`, `ibge_consultar_agregado`, `ibge_consultar_nome`, `ibge_listar_estados`, `ibge_listar_pesquisas`, `ibge_listar_regioes`, `ibge_obter_malha`, `ibge_ranking_nomes`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.
**População municipal:** busque `IBGE população município`; descreva `ibge_consultar_agregado` e chame com `indicador=populacao`, `nivel=municipio` e código IBGE. O padrão `periodos=-1` retorna o último ano e um link HTML legível da tabela no SIDRA; não apresente a URL JSON da API como link ao usuário, pois o Telegram a envia como anexo. Use MCP Brasil para o dado; não substitua por busca web enquanto o MCP estiver conectado. Se a consulta falhar, não informe um número sem fonte verificada.

### imunizacao
**Palavras e frases de descoberta:** imunização, vacinação, vacina, doses, cobertura vacinal, calendário, município, estado.
**Ferramentas deste domínio (10):** `imunizacao_buscar_datasets_pni`, `imunizacao_buscar_vacinacao`, `imunizacao_calendario_vacinacao`, `imunizacao_consultar_doses_dataset`, `imunizacao_consultar_vacina`, `imunizacao_estatisticas_por_faixa_etaria`, `imunizacao_estatisticas_por_vacina`, `imunizacao_listar_vacinas_sus`, `imunizacao_metas_cobertura`, `imunizacao_verificar_esquema_vacinal`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### inep
**Palavras e frases de descoberta:** INEP, educação, escola, ensino, ENEM, censo escolar, IDEB, indicadores educacionais.
**Ferramentas deste domínio (4):** `inep_consultar_ideb`, `inep_gerar_url_download_inep`, `inep_listar_indicadores_educacionais`, `inep_listar_microdados_inep`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### inpe
**Palavras e frases de descoberta:** INPE, queimadas, focos de calor, desmatamento, clima, satélite, monitoramento ambiental.
**Ferramentas deste domínio (4):** `inpe_alertas_deter`, `inpe_buscar_focos_queimadas`, `inpe_consultar_desmatamento`, `inpe_dados_satelite`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### ipeadata
**Palavras e frases de descoberta:** IPEAData, indicadores econômicos, séries históricas, desenvolvimento, pobreza, emprego, inflação.
**Ferramentas deste domínio (5):** `ipeadata_buscar_serie`, `ipeadata_metadados_serie`, `ipeadata_series_populares`, `ipeadata_ultimo_valor`, `ipeadata_valores_serie`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### jurisprudencia
**Palavras e frases de descoberta:** jurisprudência, decisões judiciais, acórdão, tribunal, STF, STJ, TST, súmula, repercussão geral, informativo, processo, busca jurídica, direito trabalhista, FGTS, depósitos do FGTS.
**Ferramentas deste domínio (6):** `jurisprudencia_buscar_informativos`, `jurisprudencia_buscar_jurisprudencia_stf`, `jurisprudencia_buscar_jurisprudencia_stj`, `jurisprudencia_buscar_jurisprudencia_tst`, `jurisprudencia_buscar_repercussao_geral`, `jurisprudencia_buscar_sumulas`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### listar
**Palavras e frases de descoberta:** listar ferramentas, catálogo, recursos ou entidades disponíveis no MCP.
**Ferramentas deste domínio (2):** `listar_datasets_disponiveis`, `listar_features`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### mj
**Palavras e frases de descoberta:** Ministério da Justiça, segurança pública, criminalidade, prisões, ocorrências, dados do MJ.
**Ferramentas deste domínio (4):** `mj_buscar_datasets_mj`, `mj_datasets_chave_mj`, `mj_detalhe_dataset_mj`, `mj_listar_datasets_mj`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### noticias
**Palavras e frases de descoberta:** notícias, manchetes, cobertura jornalística, atualidade, imprensa brasileira.
**Ferramentas deste domínio (4):** `noticias_buscar_noticias`, `noticias_listar_fontes`, `noticias_resumo_politica`, `noticias_ultimas_noticias`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### opendatasus
**Palavras e frases de descoberta:** OpenDataSUS, dados abertos de saúde, bases SUS, notificações, indicadores de saúde.
**Ferramentas deste domínio (7):** `opendatasus_buscar_com_filtro`, `opendatasus_buscar_datasets`, `opendatasus_consultar_datastore`, `opendatasus_consultar_srag`, `opendatasus_consultar_vacinacao`, `opendatasus_detalhar_dataset`, `opendatasus_listar_datasets_conhecidos`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### opensky
**Palavras e frases de descoberta:** OpenSky, aviação, aeronaves, voos, rastreamento ADS-B, tráfego aéreo.
**Ferramentas deste domínio (6):** `opensky_chegadas_aeroporto`, `opensky_info_opensky`, `opensky_partidas_aeroporto`, `opensky_rastrear_aeronave`, `opensky_voos_aeronave`, `opensky_voos_ao_vivo_brasil`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### pix
**Palavras e frases de descoberta:** Pix, pagamentos instantâneos, transações agregadas, município, pagador, recebedor, fraudes, MED, contestação.
**Ferramentas deste domínio (3):** `pix_contestacoes_fraudes_med`, `pix_estatisticas_nacionais`, `pix_transacoes_por_municipio`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### planejar
**Palavras e frases de descoberta:** planejar consulta, estratégia de uso de ferramentas MCP.
**Ferramentas deste domínio (1):** `planejar_consulta`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### recomendar
**Palavras e frases de descoberta:** recomendar ferramenta, descoberta de ferramenta, selecionar consulta MCP.
**Ferramentas deste domínio (1):** `recomendar_tools`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### redator
**Palavras e frases de descoberta:** redação, síntese, resumo e formatação de conteúdo.
**Ferramentas deste domínio (5):** `redator_consultar_pronome_tratamento`, `redator_formatar_data_extenso`, `redator_gerar_numeracao`, `redator_listar_tipos_documento`, `redator_validar_documento`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### rename
**Palavras e frases de descoberta:** renomear, nomenclatura, identificação de recursos.
**Ferramentas deste domínio (5):** `rename_buscar_medicamento_rename`, `rename_estatisticas_rename`, `rename_listar_grupos_terapeuticos`, `rename_listar_por_grupo_terapeutico`, `rename_verificar_disponibilidade_sus`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### saude
**Palavras e frases de descoberta:** saúde pública, SUS, hospitais, estabelecimentos, atendimentos, procedimentos, profissionais.
**Ferramentas deste domínio (15):** `saude_buscar_alertas_dengue`, `saude_buscar_estabelecimento_por_cnes`, `saude_buscar_estabelecimentos`, `saude_buscar_municipio_geocodigo`, `saude_buscar_por_coordenadas`, `saude_buscar_por_tipo`, `saude_buscar_profissionais`, `saude_buscar_situacao_gripe`, `saude_buscar_urgencias`, `saude_comparar_municipios`, `saude_consultar_leitos`, `saude_listar_bases_datasus`, `saude_listar_doencas_notificaveis`, `saude_listar_tipos_estabelecimento`, `saude_resumo_rede_municipal`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### senado
**Palavras e frases de descoberta:** Senado Federal, senador, perfil de senador, atividade parlamentar, matéria legislativa, projeto de lei, PL, PEC, tramitação, situação da matéria, votação, relatoria, despesa, CEAPS.
**Ferramentas deste domínio (29):** `senado_agenda_comissoes`, `senado_agenda_plenario`, `senado_buscar_materia`, `senado_buscar_senador`, `senado_buscar_senador_por_nome`, `senado_consultar_materia`, `senado_consultar_tramitacao_materia`, `senado_detalhe_comissao`, `senado_detalhe_materia`, `senado_detalhe_votacao`, `senado_despesas_senador`, `senado_emendas_materia`, `senado_legislatura_atual`, `senado_listar_blocos`, `senado_listar_comissoes`, `senado_listar_liderancas`, `senado_listar_senadores`, `senado_listar_votacoes`, `senado_membros_comissao`, `senado_partidos_senado`, `senado_perfil_senador_completo`, `senado_relatorias_senador`, `senado_reunioes_comissao`, `senado_textos_materia`, `senado_tipos_materia`, `senado_ufs_senado`, `senado_votacoes_recentes`, `senado_votacoes_senador`, `senado_votos_materia`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### siconfi
**Palavras e frases de descoberta:** Siconfi, Tesouro Nacional, finanças públicas, contas municipais, receitas, despesas, RREO, RGF, balanço.
**Ferramentas deste domínio (7):** `siconfi_anexos_populares`, `siconfi_consultar_dca`, `siconfi_consultar_rgf`, `siconfi_consultar_rreo`, `siconfi_extrato_entregas`, `siconfi_listar_anexos_relatorios`, `siconfi_listar_entes`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### sinesp
**Palavras e frases de descoberta:** SINESP, segurança pública, ocorrências, estatísticas criminais, dados policiais.
**Ferramentas deste domínio (6):** `sinesp_buscar_datasets_mjsp`, `sinesp_detalhar_dataset_mjsp`, `sinesp_listar_datasets_grupo_seguranca`, `sinesp_listar_datasets_mjsp`, `sinesp_listar_datasets_organizacao`, `sinesp_listar_organizacoes_mjsp`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### spu
**Palavras e frases de descoberta:** SPU, patrimônio da União, imóvel da União, terreno de marinha, ocupação, aforamento.
**Ferramentas deste domínio (8):** `spu_geo_buscar_imoveis_area_spu`, `spu_geo_consultar_ponto_spu`, `spu_geo_detalhar_camada_spu`, `spu_geo_listar_camadas_spu`, `spu_imoveis_buscar_imoveis_spu`, `spu_imoveis_info_dataset_spu`, `spu_imoveis_resumo_orgaos_spu`, `spu_imoveis_resumo_ufs_spu`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### tabua
**Palavras e frases de descoberta:** tábua de mortalidade, expectativa de vida, sobrevivência, demografia, IBGE.
**Ferramentas deste domínio (7):** `tabua_mares_buscar_portos`, `tabua_mares_consultar_tabua_mare`, `tabua_mares_listar_estados_costeiros`, `tabua_mares_listar_portos`, `tabua_mares_porto_mais_proximo`, `tabua_mares_porto_mais_proximo_geral`, `tabua_mares_tabua_mare_por_geolocalizacao`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### tce
**Palavras e frases de descoberta:** Tribunal de Contas Estadual, TCE, município, fiscalização estadual, contas, despesas, receitas, obras, licitações, processos.
**Ferramentas deste domínio (47):** `tce_ce_buscar_contratos_ce`, `tce_ce_buscar_empenhos_ce`, `tce_ce_buscar_licitacoes_ce`, `tce_ce_listar_municipios_ce`, `tce_es_buscar_contratacoes_municipios_es`, `tce_es_buscar_contratos_es`, `tce_es_buscar_licitacoes_es`, `tce_es_buscar_obras_es`, `tce_pa_buscar_conteudo_pa`, `tce_pa_buscar_diario_oficial_pa`, `tce_pa_buscar_jurisprudencia_pa`, `tce_pa_buscar_sessoes_plenarias_pa`, `tce_pe_buscar_contratos_pe`, `tce_pe_buscar_despesas_pe`, `tce_pe_buscar_fornecedores_pe`, `tce_pe_buscar_licitacoes_pe`, `tce_pe_buscar_unidades_pe`, `tce_pi_buscar_prefeitura_pi`, `tce_pi_consultar_despesas_pi`, `tce_pi_consultar_receitas_pi`, `tce_pi_listar_orgaos_pi`, `tce_pi_listar_prefeituras_pi`, `tce_rj_buscar_compras_diretas`, `tce_rj_buscar_concessoes`, `tce_rj_buscar_contratos_municipio`, `tce_rj_buscar_licitacoes`, `tce_rj_buscar_obras_paralisadas`, `tce_rj_buscar_penalidades`, `tce_rj_buscar_prestacao_contas`, `tce_rn_buscar_contratos_rn`, `tce_rn_buscar_despesas_rn`, `tce_rn_buscar_licitacoes_rn`, `tce_rn_buscar_receitas_rn`, `tce_rn_listar_jurisdicionados_rn`, `tce_rs_buscar_datasets_rs`, `tce_rs_buscar_gestao_fiscal_rs`, `tce_rs_buscar_indices_educacao_rs`, `tce_rs_buscar_indices_saude_rs`, `tce_rs_listar_municipios_rs`, `tce_sc_listar_municipios_sc`, `tce_sc_listar_unidades_gestoras_sc`, `tce_sp_consultar_despesas_sp`, `tce_sp_consultar_receitas_sp`, `tce_sp_listar_municipios_sp`, `tce_to_buscar_pessoas_to`, `tce_to_consultar_processo_to`, `tce_to_listar_pautas_to`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### tcu
**Palavras e frases de descoberta:** TCU, Tribunal de Contas da União, acórdão, auditoria, contrato, inabilitado, inidôneo, contas irregulares.
**Ferramentas deste domínio (9):** `tcu_calcular_debito`, `tcu_consultar_acordaos`, `tcu_consultar_cadirreg`, `tcu_consultar_certidoes`, `tcu_consultar_inabilitados`, `tcu_consultar_inidoneos`, `tcu_consultar_pautas_sessao`, `tcu_consultar_pedidos_congresso`, `tcu_consultar_termos_contratuais`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### transferegov
**Palavras e frases de descoberta:** Transferegov, transferência especial, emenda Pix, convênio, emenda parlamentar, plano de ação, município.
**Ferramentas deste domínio (5):** `transferegov_buscar_emenda_por_autor`, `transferegov_buscar_emendas_pix`, `transferegov_detalhe_emenda`, `transferegov_emendas_por_municipio`, `transferegov_resumo_emendas_ano`.
**Chamada natural:** `tool_search` com assunto + entidade/local + ação; `tool_describe` na ferramenta mais específica; chamada com os filtros obrigatórios e valores literais do schema. Se a primeira ferramenta listar/identificar códigos ou IDs, reutilize o valor retornado na ferramenta de detalhe/consulta.

### tse
**Palavras e frases de descoberta:** TSE, TRE, eleições, resultado eleitoral, votos, candidato eleito, presidente/presidência, governador/governadora, senador, deputado federal/estadual, prefeito/prefeita, vereador, apuração, município, UF, turno, eleição suplementar.
**Ferramentas deste domínio (15):** `tse_anos_eleitorais`, `tse_apuracao_status`, `tse_buscar_candidato`, `tse_consultar_prestacao_contas`, `tse_listar_candidatos`, `tse_listar_cargos`, `tse_listar_eleicoes`, `tse_listar_eleicoes_suplementares`, `tse_listar_estados_suplementares`, `tse_listar_municipios_eleitorais`, `tse_mapa_resultado_estados`, `tse_resultado_eleicao`, `tse_resultado_nacional`, `tse_resultado_por_estado`, `tse_resultado_por_municipio`.
**Chamada natural:** para pergunta por município, ano e cargo, localize primeiro o código eleitoral pelo nome com `tse_listar_municipios_eleitorais`; depois consulte `tse_resultado_por_municipio`. Para UF ou Brasil use `tse_resultado_por_estado`/`tse_resultado_nacional`; sempre respeite turno e cargo. As buscas aceitam nomes usuais e variantes com gênero (ex.: presidente/presidência, prefeito/prefeita, governador/governadora, deputado/deputada). Responda com resultado, ano, turno, abrangência e link oficial. Se a apuração for parcial, diga que é parcial e não declare vencedor sem status oficial do TSE. Se a fonte não devolver dados, diga que a consulta não confirmou ausência.
**Situação e formato:** resultados de 2024 e 2026 vêm dos JSON oficiais de divulgação do TSE, com resposta curta e link direto. A ferramenta também lê o arquivo oficial de totalização presidencial nacional de 2022 nos dois turnos; outros recortes de 2022 estão no dataset histórico oficial, mas não são agregados automaticamente e devem ser apresentados como limitação, nunca como zero votos. Candidaturas e ficha individual usam ZIPs oficiais de 2022/2024/2026; prestação de contas continua bloqueada pelo HTTP 403 do DivulgaCand. Este MCP não anuncia ferramentas específicas dos TREs: use as ferramentas TSE para totalizações nacionais e subnacionais; se o TSE não fornecer um recorte regional, pesquise somente o portal do TRE correspondente via `web_search` e abra a fonte com `web_extract`. Não trate snippet como dado confirmado.

### dados.gov.br
**Palavras e frases de descoberta:** dados.gov.br, dados abertos, catálogo de datasets, conjuntos de dados, organização publicadora, tema, tags, formato, ODS, reuso, INSS, previdência social, benefícios emitidos/mantidos, dados agregados previdenciários.
**Ferramentas deste domínio (11):** `dados_gov_br_buscar_conjuntos`, `dados_gov_br_buscar_tags`, `dados_gov_br_detalhar_conjunto`, `dados_gov_br_detalhar_organizacao`, `dados_gov_br_detalhar_reuso`, `dados_gov_br_listar_formatos`, `dados_gov_br_listar_observancia_legal`, `dados_gov_br_listar_ods`, `dados_gov_br_listar_organizacoes`, `dados_gov_br_listar_reusos`, `dados_gov_br_listar_temas`.
**Chamada natural:** pesquise conjunto/dataset por assunto; use `tool_describe` para os filtros; para detalhes de conjunto, organização ou reuso, passe somente o identificador retornado pela busca/listagem.

### sebrae
**Palavras e frases de descoberta:** Sebrae, pequenos negócios, empreendedorismo, MEI, microempresa, crédito para empresas, gestão empresarial, capacitação, mercado, pesquisa setorial.
**Ferramentas MCP Brasil dedicadas:** nenhuma anunciada no catálogo da versão fixada neste projeto. Não invente nomes `sebrae_*` nem afirme que há uma API Sebrae integrada.
**Chamada natural:** para procurar datasets publicados pelo Sebrae, use `dados_gov_br_buscar_conjuntos` com “Sebrae” + tema e confira a organização publicadora nos detalhes. Para conteúdos, pesquisas e orientações institucionais, use `web_search` restringindo a `sebrae.com.br` e abra a página com `web_extract`; quando a busca incluir unidades estaduais, identifique a região e cite o link da página consultada. Se o pedido exigir série estatística oficial, complemente com a fonte primária apropriada (por exemplo, IBGE ou BCB) e separe esses números de estimativas ou estudos do Sebrae.
**Resposta para Telegram:** título/tema, região, período ou data da publicação, síntese curta e até três links diretos. Identifique claramente se é dado de dataset, estudo ou conteúdo de orientação; não apresente material institucional como estatística oficial do governo.

### datajud
**Palavras e frases de descoberta:** DataJud, CNJ, consulta processual pública, NPU/número único, classe processual, assunto jurídico, órgão julgador, movimentações, medidas protetivas/MPU, estatísticas agregadas.
**Ferramentas deste domínio (12):** `datajud_buscar_processos`, `datajud_buscar_processo_por_numero`, `datajud_buscar_processos_por_classe`, `datajud_buscar_processos_por_assunto`, `datajud_buscar_processos_por_orgao`, `datajud_buscar_processos_avancado`, `datajud_consultar_movimentacoes`, `datajud_buscar_medidas_protetivas`, `datajud_buscar_mpu_concedidas`, `datajud_buscar_mpu_por_tipo`, `datajud_estatisticas_mpu`, `datajud_timeline_mpu`.
**Chamada natural:** escolha a busca por número, classe, assunto ou órgão conforme a pergunta; em busca avançada use códigos documentados e cursor devolvido. Respostas de processo/MPU são renderizadas como cartões curtos, até 8 registros, com fonte CNJ; MPU neste grupo significa Medidas Protetivas de Urgência. Para MPU, use ferramentas estatísticas/agregadas ou filtros temporais documentados; não tente identificar partes. Timeout/HTTP 429 significa indisponibilidade ou limitação do CNJ, nunca ausência de processos.

### transparencia
**Palavras e frases de descoberta:** Portal da Transparência, gastos federais, despesas públicas, contratos, licitações, convênios, emendas, servidores, remuneração, viagens, sanções, benefícios sociais, órgãos, CPF/CNPJ (somente consultas permitidas pelo schema); empresas habilitadas/imunes/isentas, benefícios fiscais, transferências emergenciais, coronavírus/COVID, repasses da pandemia.
**Ferramentas deste domínio (54):** `transparencia_buscar_acordos_leniencia`, `transparencia_buscar_cartoes_pagamento`, `transparencia_buscar_contrato_numero`, `transparencia_buscar_contratos`, `transparencia_buscar_contratos_geral`, `transparencia_buscar_contratos_licitacao`, `transparencia_buscar_convenio_numero`, `transparencia_buscar_convenios`, `transparencia_buscar_documentos_despesa`, `transparencia_buscar_documentos_emenda`, `transparencia_buscar_emendas`, `transparencia_buscar_empenhos_licitacao`, `transparencia_buscar_empresas_beneficios_fiscais`, `transparencia_buscar_imoveis_funcionais`, `transparencia_buscar_itens_contratados`, `transparencia_buscar_itens_empenho`, `transparencia_buscar_itens_licitados`, `transparencia_buscar_licitacao_por_processo`, `transparencia_buscar_licitacoes`, `transparencia_buscar_nota_fiscal_chave`, `transparencia_buscar_notas_fiscais`, `transparencia_buscar_participantes_licitacao`, `transparencia_buscar_pep`, `transparencia_buscar_permissionarios_imoveis`, `transparencia_buscar_remuneracoes_servidores`, `transparencia_buscar_renuncias_fiscais`, `transparencia_buscar_sancoes`, `transparencia_buscar_servidores`, `transparencia_buscar_servidores_por_orgao`, `transparencia_buscar_termos_aditivos`, `transparencia_buscar_unidades_gestoras`, `transparencia_buscar_viagens_orgao`, `transparencia_consultar_beneficio_social`, `transparencia_consultar_bolsa_familia`, `transparencia_consultar_cnpj`, `transparencia_consultar_coronavirus_despesas`, `transparencia_consultar_coronavirus_transferencias`, `transparencia_consultar_cpf`, `transparencia_consultar_despesas`, `transparencia_consultar_despesas_funcional`, `transparencia_consultar_despesas_orgao`, `transparencia_consultar_garantia_safra`, `transparencia_consultar_peti`, `transparencia_consultar_seguro_defeso`, `transparencia_consultar_viagens`, `transparencia_detalhar_contrato`, `transparencia_detalhar_convenio`, `transparencia_detalhar_licitacao`, `transparencia_detalhar_sancao`, `transparencia_detalhar_servidor`, `transparencia_detalhar_viagem`, `transparencia_listar_funcoes_cargos`, `transparencia_listar_modalidades_licitacao`, `transparencia_listar_orgaos`.
**Chamada natural:** delimite assunto, órgão/ente e período; para detalhar contrato, licitação, servidor, convênio, viagem ou sanção, primeiro obtenha o identificador pela busca e reutilize-o. Respeite limites temporais e filtros obrigatórios do schema.
