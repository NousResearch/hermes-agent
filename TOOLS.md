# TOOLS.md — Hermes + MCP Brasil

Catálogo atualizado em 2026-12-01 a partir dos schemas vivos: **548 ferramentas registradas** no serviço MCP Brasil, incluindo 90 ferramentas de datasets habilitadas e `senado_despesas_senador` do bootstrap local. Servidor `mcp-brasil` (`http://mcp-brasil:8061/mcp`). Use este índice para navegação; `tool_describe` é a autoridade para a chamada atual.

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

## Ferramentas Hermes no Telegram

### Ativas

Tool names atualmente expostos: `browser_cdp`, `browser_dialog`, `browser_exec`, `browser_vault`, `clarify`, `computer_use`, `cronjob_manage`, `delegate_task`, `execute_code`, `image_generate`, `manage_connections`, `memory`, `patch`, `process_manage`, `read_file`, `search_files`, `session_search`, `skill_manage`, `skill_view`, `skills_list`, `terminal`, `text_to_speech`, `todo_list`, `vision_analyze`, `web_extract`, `web_search`, `write_file`.

### Desativadas

Tool names atualmente não expostos: `kanban_attach`, `kanban_attach_url`, `kanban_attachments`, `kanban_block`, `kanban_comment`, `kanban_complete`, `kanban_create`, `kanban_heartbeat`, `kanban_link`, `kanban_list`, `kanban_request_changes`, `kanban_request_review`, `kanban_show`, `kanban_unblock`, `video_analyze`, `video_generate`, `x_search`, `xai_video_edit`, `xai_video_extend`. Speech-to-Text (`stt`) e A2A não estão habilitados como toolsets nesta configuração.

Fonte: `hermes tools list --platform telegram`. Ferramentas desativadas não devem ser apresentadas como ativas.

## Validação MCP Brasil

- `hermes mcp test mcp-brasil`: conexão aprovada; o gateway descobriu 548 ferramentas no reteste de 2026-12-01.
- `listar_features`: 71 features ativas e 1 pulada (`anuncios_eleitorais`, sem `META_ACCESS_TOKEN`). As 15 features locais de datasets estão habilitadas sob demanda; 11/15 caches estão populados após os testes. `anac_tarifas` requer refresh manual; `inep_censo_escolar`, `inep_enem` e `spu_siapa` falharam por TLS/403; a votação TSE foi carregada, mas consulta nacional usa UF omitida (não `BR`).
- A amostragem confirmou tabelas compactas em ANAC Pontualidade/RAB/VRA, ANP, ISP-RJ, TSE Bens/Candidatos/FEFC/Redes/Votação e pesquisa CVM. Os datasets não foram baixados em startup; o cache é persistente em `.hermes-docker/mcp-brasil-datasets`.
- Chamadas de leitura recentes: `senado_listar_senadores` (81 registros), `camara_listar_deputados` com UF SP e `pix_estatisticas_nacionais` para 2025-01/top 1 retornaram sem erro, incluindo uma chamada pelo bridge `tool_call` para a lista do Senado. O Pix sem período/top baixo expirou no cliente; a consulta filtrada respondeu.
- **Atenção:** registro/schema e chamadas de amostra não significam que as 548 ferramentas foram individualmente aprovadas. Cada ferramenta que exige filtros ou IDs precisa de uma consulta válida; credenciais, endpoints e disponibilidade variam por órgão.
- **Descobertas não equivalem a ferramentas individualmente aprovadas.** A validação é incremental por domínio; chamadas sem filtros só servem para ferramentas que aceitam consulta ampla. As demais requerem argumentos reais e plausíveis.
- Retestes funcionais recentes: Senado (perfil de Romário), Câmara (perfil de Aécio e despesas 2024), Pix (municipal, agregado nacional, MED), TCU (termos contratuais), Siconfi (entes), Atlas da Violência (catálogos, séries e valores Brasil/UF/região/município) e TCE-ES (obras, com e sem busca textual).
- Pesquisa legislativa retestada em 2026-12-01: PL 2338/2023 retornou pela busca e detalhe atuais do Senado e pela Câmara. Senado usa `/processo`, serviço substituto oficial; respostas compactas, com situação e links. STF (HTTP 404) e STJ (HTTP 403) estão indisponíveis na integração automática; adapters apontam os portais oficiais e não afirmam ausência de resultados. Use `web_search`/`web_extract` para continuar na fonte primária.
- Resultados eleitorais retestados em 2026-12-01: TSE CDN trouxe resultados presidenciais nacional e governadores por UF em 2026, e prefeito/vereador em 2024; códigos de município foram resolvidos pelo catálogo eleitoral. O TSE removeu do CDN os arquivos de divulgação de 2022 (HTTP 404); a adaptação lê diretamente o arquivo histórico presidencial nacional (turnos 1 e 2) e informa a limitação para outros recortes, com link ao dataset oficial.
- Atlas da Violência usa adapters locais para a API CMS atual do IPEA e a rota oficial atual de valores. Uma série pode não ter observações em determinado escopo sem que isso seja erro de transporte.
- TCE-ES `tce_es_buscar_obras_es` usa um recurso CKAN oficial ativo. A fonte não fornece `ValorInicial`; esse campo não deve ser inferido.
- `siconfi_listar_anexos_relatorios` continua com timeout. As falhas 401/403/404/500 e de DNS vistas em outros órgãos são limitações de serviço, autorização ou rota, não resultados vazios.
- A última varredura de 162 schemas sem argumentos não substitui testes funcionais com filtros para as outras ferramentas. Não chamar APIs com parâmetros inventados.

### Pendências e limitações confirmadas

- **Dados.gov.br:** ferramentas disponibilizadas quando a variável de API key está presente: `dados_gov_br_buscar_conjuntos`, `dados_gov_br_detalhar_conjunto`, `dados_gov_br_listar_organizacoes`, `dados_gov_br_detalhar_organizacao`, `dados_gov_br_listar_temas`, `dados_gov_br_buscar_tags`, `dados_gov_br_listar_formatos`, `dados_gov_br_listar_ods`, `dados_gov_br_listar_observancia_legal`, `dados_gov_br_listar_reusos` e `dados_gov_br_detalhar_reuso`. O cliente central envia a chave pelo header `chave-api-dados-abertos`; não copiá-la para documentação, logs ou Git. A listagem de reúso já apresentou erro 400 do backend (“ID usuário token consumidor não encontrado”), mesmo com a variável configurada; tratar como falha do serviço, nunca como ausência de resultados.

- **BPS:** a API oficial rejeita consulta sem filtros, mas as ferramentas atuais `bps_consultar_precos_saude`, `bps_buscar_medicamento_bps` e `bps_buscar_catmat_bps` chamam o cliente sem filtro ao servidor (os helpers filtram localmente depois da leitura). Essas buscas precisam de correção no contrato/cliente; não inventar nomes de parâmetros. A documentação pública identifica a rota BPS e descreve parâmetros alinhados ao `consultarMaterial`.
- **Credenciais:** `DADOS_GOV_BR_API_KEY`, `TRANSPARENCIA_API_KEY` e `DATAJUD_API_KEY` estão configuradas no arquivo local ignorado pelo Git `.hermes-docker/mcp-brasil.env` e são injetadas no serviço `mcp-brasil` pelo `env_file` do Compose. Mantenha os valores somente nesse arquivo local. O grupo de Transparência tem 54 ferramentas. A chave DataJud está presente; em 2026-12-01, `datajud_estatisticas_mpu` para TJMG/2024 ultrapassou 30 s e buscas por termo e classe receberam HTTP 429 (limite do upstream). Os schemas e a conexão MCP estão ativos, mas as consultas CNJ não puderam ser validadas por causa da limitação externa. Não há feature separada `dpj_*` nesta versão; o acesso CNJ registrado aqui é DataJud. A busca Hidroweb da ANA retorna 401. A documentação atual da ANA descreve o Hidro Webservice com fluxo de autenticação SSO e solicitação de acesso à equipe `hidro@ana.gov.br`; o adapter atual ainda aponta para a rota Hidroweb antiga e não implementa esse fluxo. A chave opcional `META_ACCESS_TOKEN` pode estar ausente; o grupo correspondente pode ser ignorado no startup.
- **Serviços externos:** FNDE Fundeb retornou 500 mesmo com ano/UF válidos; TCU inabilitados/inidôneos 404; TCE-SC 403; SINESP falhou em DNS; anexos Siconfi deram timeout. No TSE, o DivulgaCand retorna 403; resultados 2024/2026 e candidaturas 2022/2024/2026 usam arquivos oficiais alternativos. A prestação de contas ainda depende da API bloqueada e aponta o dataset oficial sem inventar dados.
- **Filtros:** `tce_to_buscar_pessoas_to` exige filtro. Resposta de API a uma consulta sem parâmetros não é evidência de ausência de dados.

### Portal da Transparência — ferramentas ativas

Com `TRANSPARENCIA_API_KEY` configurada, o servidor anunciou 54 ferramentas: `transparencia_buscar_contratos`, `transparencia_consultar_despesas`, `transparencia_buscar_servidores`, `transparencia_buscar_licitacoes`, `transparencia_consultar_bolsa_familia`, `transparencia_buscar_sancoes`, `transparencia_buscar_emendas`, `transparencia_consultar_viagens`, `transparencia_buscar_convenios`, `transparencia_buscar_cartoes_pagamento`, `transparencia_buscar_pep`, `transparencia_buscar_acordos_leniencia`, `transparencia_buscar_notas_fiscais`, `transparencia_consultar_beneficio_social`, `transparencia_consultar_cpf`, `transparencia_consultar_cnpj`, `transparencia_detalhar_contrato`, `transparencia_detalhar_servidor`, `transparencia_buscar_imoveis_funcionais`, `transparencia_buscar_permissionarios_imoveis`, `transparencia_buscar_renuncias_fiscais`, `transparencia_buscar_empresas_beneficios_fiscais`, `transparencia_listar_orgaos`, `transparencia_consultar_coronavirus_transferencias`, `transparencia_consultar_coronavirus_despesas`, `transparencia_buscar_viagens_orgao`, `transparencia_detalhar_viagem`, `transparencia_buscar_remuneracoes_servidores`, `transparencia_buscar_servidores_por_orgao`, `transparencia_listar_funcoes_cargos`, `transparencia_consultar_seguro_defeso`, `transparencia_consultar_garantia_safra`, `transparencia_consultar_peti`, `transparencia_detalhar_licitacao`, `transparencia_buscar_licitacao_por_processo`, `transparencia_buscar_participantes_licitacao`, `transparencia_listar_modalidades_licitacao`, `transparencia_buscar_itens_licitados`, `transparencia_buscar_empenhos_licitacao`, `transparencia_buscar_contratos_licitacao`, `transparencia_buscar_unidades_gestoras`, `transparencia_buscar_documentos_emenda`, `transparencia_consultar_despesas_orgao`, `transparencia_consultar_despesas_funcional`, `transparencia_buscar_documentos_despesa`, `transparencia_buscar_itens_empenho`, `transparencia_detalhar_convenio`, `transparencia_buscar_convenio_numero`, `transparencia_buscar_contratos_geral`, `transparencia_buscar_contrato_numero`, `transparencia_buscar_termos_aditivos`, `transparencia_buscar_itens_contratados`, `transparencia_detalhar_sancao` e `transparencia_buscar_nota_fiscal_chave`.

O cliente envia a chave no header `chave-api-dados`. Testes somente leitura após ativação: `transparencia_listar_modalidades_licitacao`, `transparencia_listar_orgaos`, `transparencia_buscar_emendas` e `transparencia_buscar_sancoes` retornaram sem erro; licitações retornou sem erro com filtro temporal de um mês. A API exige janela de até um mês nesse endpoint.

## Índice de intenção para `tool_search`

Este índice é um guia de roteamento para o modelo; não altera o ranking interno BM25 do Hermes. Busque com termos do domínio **e** do pedido (entidade, local, período e ação), não apenas com o nome da instituição. O índice cobre 548 ferramentas anunciadas pelo gateway, incluindo Dados.gov.br, DataJud, Transparência e 90 ferramentas de datasets locais; a composição e os nomes foram conferidos com `tools/list` ao vivo. Descrições, campos e obrigatoriedade completos ficam no catálogo imediatamente abaixo.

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
**Chamada natural:** escolha a busca por número, classe, assunto ou órgão conforme a pergunta; em busca avançada use códigos documentados e cursor devolvido. Para MPU, use ferramentas estatísticas/agregadas ou filtros temporais documentados; não tente identificar partes.

### transparencia
**Palavras e frases de descoberta:** Portal da Transparência, gastos federais, despesas públicas, contratos, licitações, convênios, emendas, servidores, remuneração, viagens, sanções, benefícios sociais, órgãos, CPF/CNPJ (somente consultas permitidas pelo schema); empresas habilitadas/imunes/isentas, benefícios fiscais, transferências emergenciais, coronavírus/COVID, repasses da pandemia.
**Ferramentas deste domínio (54):** `transparencia_buscar_acordos_leniencia`, `transparencia_buscar_cartoes_pagamento`, `transparencia_buscar_contrato_numero`, `transparencia_buscar_contratos`, `transparencia_buscar_contratos_geral`, `transparencia_buscar_contratos_licitacao`, `transparencia_buscar_convenio_numero`, `transparencia_buscar_convenios`, `transparencia_buscar_documentos_despesa`, `transparencia_buscar_documentos_emenda`, `transparencia_buscar_emendas`, `transparencia_buscar_empenhos_licitacao`, `transparencia_buscar_empresas_beneficios_fiscais`, `transparencia_buscar_imoveis_funcionais`, `transparencia_buscar_itens_contratados`, `transparencia_buscar_itens_empenho`, `transparencia_buscar_itens_licitados`, `transparencia_buscar_licitacao_por_processo`, `transparencia_buscar_licitacoes`, `transparencia_buscar_nota_fiscal_chave`, `transparencia_buscar_notas_fiscais`, `transparencia_buscar_participantes_licitacao`, `transparencia_buscar_pep`, `transparencia_buscar_permissionarios_imoveis`, `transparencia_buscar_remuneracoes_servidores`, `transparencia_buscar_renuncias_fiscais`, `transparencia_buscar_sancoes`, `transparencia_buscar_servidores`, `transparencia_buscar_servidores_por_orgao`, `transparencia_buscar_termos_aditivos`, `transparencia_buscar_unidades_gestoras`, `transparencia_buscar_viagens_orgao`, `transparencia_consultar_beneficio_social`, `transparencia_consultar_bolsa_familia`, `transparencia_consultar_cnpj`, `transparencia_consultar_coronavirus_despesas`, `transparencia_consultar_coronavirus_transferencias`, `transparencia_consultar_cpf`, `transparencia_consultar_despesas`, `transparencia_consultar_despesas_funcional`, `transparencia_consultar_despesas_orgao`, `transparencia_consultar_garantia_safra`, `transparencia_consultar_peti`, `transparencia_consultar_seguro_defeso`, `transparencia_consultar_viagens`, `transparencia_detalhar_contrato`, `transparencia_detalhar_convenio`, `transparencia_detalhar_licitacao`, `transparencia_detalhar_sancao`, `transparencia_detalhar_servidor`, `transparencia_detalhar_viagem`, `transparencia_listar_funcoes_cargos`, `transparencia_listar_modalidades_licitacao`, `transparencia_listar_orgaos`.
**Chamada natural:** delimite assunto, órgão/ente e período; para detalhar contrato, licitação, servidor, convênio, viagem ou sanção, primeiro obtenha o identificador pela busca e reutilize-o. Respeite limites temporais e filtros obrigatórios do schema.


## Catálogo de ferramentas MCP Brasil

Descrições e campos foram obtidos do servidor vivo. `required` indica a obrigatoriedade declarada no schema; a API pode exigir filtros adicionais descritos pelo tool.

### `ana` — 3 tools

- **`ana_buscar_estacoes`** — Busca estações hidrológicas da ANA no sistema Hidroweb. Permite pesquisar estações fluviométricas e pluviométricas por código, nome, rio, bacia ou sub-bacia hidrográfica. Args: codigo_estacao: Código da estação (ex: "60435000"). codigo_rio: Código do rio para filtrar. codigo_bacia: Código da bacia hidrográfica. codigo_sub_bacia: Código da sub-bacia. nome_estacao: Nome da estação (busca parcial). tipo_estacao: Tipo da estação (1=Fluviométrica, 2=Pluviométrica). Returns: Tabela com as estações encontradas.
  - Parâmetros: `codigo_bacia` (object; opcional); padrão None; `codigo_estacao` (object; opcional); padrão None; `codigo_rio` (object; opcional); padrão None; `codigo_sub_bacia` (object; opcional); padrão None; `nome_estacao` (object; opcional); padrão None; `tipo_estacao` (object; opcional); padrão None.
- **`ana_consultar_telemetria`** — Consulta dados telemétricos de uma estação hidrológica da ANA. Retorna leituras de nível da água, vazão e precipitação (chuva) de uma estação. Os dados são coletados automaticamente por sensores em tempo real. Args: codigo_estacao: Código da estação (ex: "60435000"). data_inicio: Data inicial no formato dd/MM/yyyy (opcional). data_fim: Data final no formato dd/MM/yyyy (opcional). Returns: Tabela com os dados telemétricos.
  - Parâmetros: `codigo_estacao` (string; obrigatório); `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None.
- **`ana_monitorar_reservatorios`** — Monitora reservatórios do Sistema de Acompanhamento de Reservatórios (SAR) da ANA. Retorna dados de volume útil, cota, vazão afluente e defluente dos principais reservatórios brasileiros. Útil para acompanhar a situação hídrica e o nível dos reservatórios de hidrelétricas. Args: codigo_reservatorio: Código do reservatório (opcional). data_inicio: Data inicial no formato dd/MM/yyyy (opcional). data_fim: Data final no formato dd/MM/yyyy (opcional). Returns: Tabela com os dados dos reservatórios.
  - Parâmetros: `codigo_reservatorio` (object; opcional); padrão None; `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None.

### `aneel` — 4 tools

- **`aneel_buscar_datasets_aneel`** — Busca datasets ANEEL por palavra-chave (full-text sobre títulos/descrições). Args: termo: Palavra-chave (ex: 'solar', 'tarifa', 'reclamação'). limite: Máximo (padrão 20, máx 100).
  - Parâmetros: `limite` (integer; opcional); padrão 20; `termo` (string; obrigatório).
- **`aneel_datasets_chave_aneel`** — Lista curada dos datasets ANEEL mais importantes (offline).
  - Parâmetros: nenhum.
- **`aneel_detalhe_dataset_aneel`** — Detalhe completo de um dataset ANEEL, com URLs dos recursos para download. Args: package_id: Nome do package (ex: 'siga-sistema-de-informacoes-de-geracao-da-aneel').
  - Parâmetros: `package_id` (string; obrigatório).
- **`aneel_listar_datasets_aneel`** — Lista os datasets publicados no portal ANEEL. Args: filtro: Substring a filtrar pelos nomes de packages. limite: Máximo exibido (padrão 50, máx 500).
  - Parâmetros: `filtro` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50.

### `antt` — 4 tools

- **`antt_buscar_datasets_antt`** — Busca datasets ANTT por palavra-chave. Args: termo: Palavra-chave (ex: 'acidente', 'pedágio', 'carga'). limite: Máximo (padrão 20, máx 100).
  - Parâmetros: `limite` (integer; opcional); padrão 20; `termo` (string; obrigatório).
- **`antt_datasets_chave_antt`** — Datasets ANTT mais usados (curadoria, offline).
  - Parâmetros: nenhum.
- **`antt_detalhe_dataset_antt`** — Detalhe de um dataset ANTT com URLs dos recursos para download. Args: package_id: Nome do package (ex: 'acidentes-rodovias').
  - Parâmetros: `package_id` (string; obrigatório).
- **`antt_listar_datasets_antt`** — Lista datasets do portal ANTT. Args: filtro: Substring para filtrar por nome. limite: Máximo (padrão 50, máx 500).
  - Parâmetros: `filtro` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50.

### `anvisa` — 10 tools

As consultas cadastrais usam o CSV oficial de medicamentos da ANVISA (`DADOS_ABERTOS_MEDICAMENTOS.csv`), em cache persistente por até 24 horas. A busca online do Bulário pode responder HTTP 403; por isso, consultas de medicamentos, empresas, categorias e situação do registro leem a base aberta. A base cadastral não contém os PDFs das bulas: `anvisa_consultar_bula` encaminha ao Bulário oficial e informa essa limitação, sem simular resultado. Fonte: [índice de dados abertos da ANVISA](https://dados.anvisa.gov.br/dados/).

- **`anvisa_buscar_genericos`** — Busca registros da categoria Genérico pelo nome do produto ou princípio ativo na base aberta oficial. Não estabelece equivalência terapêutica. Args: nome: Nome do medicamento ou princípio ativo. pagina: Página de resultados (padrão: 1). Returns: Lista resumida com fonte oficial.
  - Parâmetros: `nome` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`anvisa_buscar_medicamento`** — Busca registros pelo nome comercial na base aberta de medicamentos da ANVISA. Retorna situação cadastral e campos do registro. Args: nome: Nome comercial. pagina: Página de resultados (padrão: 1).
  - Parâmetros: `nome` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`anvisa_buscar_por_categoria`** — Busca na base aberta por categoria regulatória, opcionalmente combinada com o nome do produto. Args: categoria: Categoria; nome: Nome do produto (opcional); pagina: Página de resultados (padrão: 1).
  - Parâmetros: `categoria` (string; obrigatório); `nome` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`anvisa_buscar_por_empresa`** — Busca diretamente pelo nome da empresa detentora do registro no cadastro aberto. Args: empresa: Nome ou trecho da razão social; pagina: Página de resultados (padrão: 1).
  - Parâmetros: `empresa` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`anvisa_buscar_por_principio_ativo`** — Busca registros por princípio ativo na base aberta da ANVISA. Args: principio_ativo: Nome do princípio ativo; pagina: Página de resultados (padrão: 1).
  - Parâmetros: `pagina` (integer; opcional); padrão 1; `principio_ativo` (string; obrigatório).
- **`anvisa_consultar_bula`** — Informa a indisponibilidade temporária da consulta automatizada e direciona ao Bulário Eletrônico oficial. A base CSV não contém URLs de bulas. Args: numero_processo: Número do processo ANVISA.
  - Parâmetros: `numero_processo` (string; obrigatório).
- **`anvisa_informacoes_bula`** — Informa as seções padrão de uma bula de medicamento no Brasil. Útil para orientar o usuário sobre o que encontrar em uma bula e como interpretar as informações. Segue o padrão definido pela ANVISA. Returns: Lista das seções padrão de uma bula.
  - Parâmetros: nenhum.
- **`anvisa_listar_categorias`** — Lista as categorias regulatórias de medicamentos da ANVISA. Categorias incluem: Novo, Genérico, Similar, Biológico, Específico, Fitoterápico, Dinamizado e Radiofármaco. Cada medicamento registrado pertence a uma dessas categorias. Returns: Tabela com códigos e descrições das categorias.
  - Parâmetros: nenhum.
- **`anvisa_resumo_regulatorio`** — Resume os campos cadastrais disponíveis para nome ou princípio ativo; não inclui bula. Args: nome: Nome do medicamento ou princípio ativo.
  - Parâmetros: `nome` (string; obrigatório).
- **`anvisa_verificar_registro`** — Consulta número, situação e validade no cadastro aberto. Presença na base não é tratada automaticamente como registro válido. Args: nome: Nome do medicamento.
  - Parâmetros: `nome` (string; obrigatório).

### `atlas` — 7 tools

- **`atlas_violencia_consultar_serie_violencia`** — Consulta metadados de uma série específica do Atlas. Retorna o nome/título da série. Útil para confirmar o que uma série representa antes de consultar seus valores. Args: serie_id: ID da série. Returns: Metadados da série.
  - Parâmetros: `serie_id` (integer; obrigatório).
- **`atlas_violencia_consultar_valores_por_regiao`** — Consulta valores de uma série filtrados por regiões específicas. Ideal para comparar estados ou municípios específicos. Para municípios, use abrangencia=4 e códigos IBGE (ex: "3304557" para Rio de Janeiro, "3550308" para São Paulo). Args: serie_id: ID da série (obtido via listar_series_tema). regioes: Códigos separados por vírgula (ex: "33,35" para RJ e SP). abrangencia: Escopo: 1=País, 2=Região, 3=UF, 4=Município. Returns: Tabela com dados filtrados por região.
  - Parâmetros: `abrangencia` (integer; opcional); padrão 3; `regioes` (string; obrigatório); `serie_id` (integer; obrigatório).
- **`atlas_violencia_consultar_valores_violencia`** — Consulta valores de uma série temporal do Atlas da Violência pela rota atual de valores do IPEA. Retorna contagens/taxas para a abrangência geográfica escolhida (1=País, 2=Região, 3=UF, 4=Município); algumas séries podem não ter observações em todos os escopos.
  - Parâmetros: `abrangencia` (integer; opcional); padrão 3; `serie_id` (integer; obrigatório).
- **`atlas_violencia_listar_fontes_violencia`** — Lista as fontes de dados do Atlas da Violência. Retorna as fontes primárias (SIM/DataSUS, IBGE, etc.) de onde os dados do Atlas são extraídos. Returns: Lista de fontes com ID e nome.
  - Parâmetros: nenhum.
- **`atlas_violencia_listar_metadados_violencia`** — Lista unidades de medida e periodicidades do Atlas da Violência. Retorna as unidades (taxa por 100mil, quantidade, proporção) e periodicidades (anual, mensal, etc.) disponíveis nas séries. Returns: Unidades e periodicidades disponíveis.
  - Parâmetros: nenhum.
- **`atlas_violencia_listar_series_tema`** — Lista as séries de dados disponíveis para um tema do Atlas. Cada tema contém múltiplas séries (ex: "Homicídios" tem séries para total, por sexo, por raça, taxa por 100mil, etc.). Use o ID da série para consultar os valores com consultar_valores_violencia. Args: tema_id: ID do tema (obtido via listar_temas_violencia). Returns: Lista de séries com ID e título.
  - Parâmetros: `tema_id` (integer; obrigatório).
- **`atlas_violencia_listar_temas_violencia`** — Lista todos os temas disponíveis no Atlas da Violência. Retorna os temas (grupos temáticos) com seus IDs para uso em consultas de séries e dados. Inclui homicídios, violência por gênero, raça, armas de fogo, trânsito e mais. Returns: Lista de temas com ID e título.
  - Parâmetros: nenhum.

### `b3` — 6 tools

- **`b3_blue_chips`** — Cotações das principais blue chips da B3. Sem `BRAPI_TOKEN`, retorna somente os quatro tickers de teste públicos (`PETR4`, `VALE3`, `ITUB4`, `MGLU3`) e identifica a cobertura parcial; com token, consulta os 15 símbolos individualmente.
  - Parâmetros: nenhum.
- **`b3_cotacao_ativo`** — Cotação real-time de uma ação/FII/BDR na B3. Args: ticker: Símbolo (ex: 'PETR4', 'VALE3', 'MXRF11').
  - Parâmetros: `ticker` (string; obrigatório).
- **`b3_cotacoes_multiplas`** — Cotações de múltiplos ativos em uma tabela. Sem `BRAPI_TOKEN`, somente os quatro tickers de teste da brapi.dev estão liberados; outros ativos podem retornar HTTP 401. Configure ``BRAPI_TOKEN`` para consultar a cobertura completa. Args: tickers: Símbolos separados por vírgula (ex: 'PETR4,VALE3,ITUB4').
  - Parâmetros: `tickers` (string; obrigatório).
- **`b3_historico_ativo`** — Histórico de cotações de um ativo. Args: ticker: Símbolo (ex: 'PETR4'). periodo: '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', 'max'. intervalo: '1d' (diário), '1wk' (semanal), '1mo' (mensal).
  - Parâmetros: `intervalo` (string; opcional); padrão 1d; `periodo` (string; opcional); padrão 1mo; `ticker` (string; obrigatório).
- **`b3_indices_b3`** — Cotações dos principais índices da B3 (Ibovespa, IFIX, etc.). **Requer BRAPI_TOKEN** (índices são endpoint restrito). Sem token, retorna apenas o catálogo dos índices disponíveis; atualmente esse token não está configurado.
  - Parâmetros: nenhum.
- **`b3_top_ativos_volume`** — Lista ativos da B3 ordenados por volume (desc). Args: tipo: 'stock' (ações), 'fund' (FIIs), 'bdr'. limite: Top N (padrão 15, máx 100).
  - Parâmetros: `limite` (integer; opcional); padrão 15; `tipo` (string; opcional); padrão stock.

### `bacen` — 9 tools

- **`bacen_buscar_serie`** — Busca séries no catálogo do BCB por nome ou descrição. Busca por texto sem acentos (ex: 'inflacao' encontra 'Inflação'). Retorna séries com código, nome, categoria e periodicidade. Args: termo: Termo de busca (mínimo 2 caracteres). Returns: Séries encontradas ou sugestão de termos.
  - Parâmetros: `termo` (string; obrigatório).
- **`bacen_calcular_variacao`** — Calcula a variação percentual de uma série do BCB entre datas ou períodos. Mostra variação absoluta e percentual, além de estatísticas (máximo, mínimo, média, amplitude). Útil para análise de tendências. Args: codigo: Código da série no SGS/BCB. data_inicial: Data inicial (yyyy-MM-dd ou dd/MM/yyyy). data_final: Data final (yyyy-MM-dd ou dd/MM/yyyy). periodos: Alternativa: usar os últimos N períodos (ignora datas). Returns: Análise de variação da série.
  - Parâmetros: `codigo` (integer; obrigatório); `data_final` (object; opcional); padrão None; `data_inicial` (object; opcional); padrão None; `periodos` (object; opcional); padrão None.
- **`bacen_comparar_series`** — Compara 2 a 5 séries temporais do BCB no mesmo período. Calcula variação, máximo, mínimo e média de cada série, e ordena por variação percentual. Útil para análise comparativa. Args: codigos: Lista de 2 a 5 códigos de séries para comparar. data_inicial: Data inicial (yyyy-MM-dd ou dd/MM/yyyy). data_final: Data final (yyyy-MM-dd ou dd/MM/yyyy). Returns: Ranking comparativo das séries.
  - Parâmetros: `codigos` (array; obrigatório); `data_final` (string; obrigatório); `data_inicial` (string; obrigatório).
- **`bacen_consultar_serie`** — Consulta valores de uma série temporal do Banco Central por código. Retorna dados históricos com data e valor de qualquer série do SGS (Sistema Gerenciador de Séries Temporais). O catálogo tem 190+ séries populares. Use buscar_serie() para encontrar códigos. Args: codigo: Código da série no SGS/BCB (ex: 433 para IPCA, 432 para Selic). data_inicial: Data inicial yyyy-MM-dd ou dd/MM/yyyy (opcional). data_final: Data final yyyy-MM-dd ou dd/MM/yyyy (opcional). Returns: Tabela com dados da série.
  - Parâmetros: `codigo` (integer; obrigatório); `data_final` (object; opcional); padrão None; `data_inicial` (object; opcional); padrão None.
- **`bacen_expectativas_focus`** — Consulta expectativas do mercado do Boletim Focus do BCB. O Boletim Focus é publicado semanalmente pelo Banco Central com as projeções do mercado para os principais indicadores econômicos. Indicadores disponíveis: IPCA, IGP-M, Selic, Câmbio, PIB. Args: indicador: Indicador econômico (IPCA, IGP-M, Selic, Câmbio, PIB). Padrão: IPCA. data_inicio: Data mínima das expectativas (YYYY-MM-DD). Opcional. limite: Número máximo de registros (padrão 10). Returns: Tabela com expectativas do mercado.
  - Parâmetros: `data_inicio` (object; opcional); padrão None; `indicador` (string; opcional); padrão IPCA; `limite` (integer; opcional); padrão 10.
- **`bacen_indicadores_atuais`** — Obtém os valores mais recentes dos principais indicadores econômicos. Consulta em paralelo: Selic (a.a.), IPCA mensal, IPCA 12 meses, Dólar PTAX (venda) e IBC-Br. Útil para um panorama rápido da economia. Returns: Tabela com indicadores atuais.
  - Parâmetros: nenhum.
- **`bacen_metadados_serie`** — Obtém metadados/informações de uma série do Banco Central. Retorna nome, periodicidade, unidade, fonte e outras informações. Tenta o endpoint de metadados e, se indisponível, usa o catálogo interno. Args: codigo: Código da série no SGS/BCB. Returns: Informações da série.
  - Parâmetros: `codigo` (integer; obrigatório).
- **`bacen_series_populares`** — Lista as 190+ séries temporais do BCB disponíveis no catálogo. Inclui séries de juros, inflação, câmbio, PIB, emprego, crédito, fiscal, setor externo, agregados monetários, poupança e expectativas. Use o código da série com consultar_serie() ou ultimos_valores(). Args: categoria: Filtrar por categoria (ex: Juros, Inflação, Câmbio). Opcional. Returns: Lista de séries agrupadas por categoria.
  - Parâmetros: `categoria` (object; opcional); padrão None.
- **`bacen_ultimos_valores`** — Obtém os últimos N valores de uma série temporal do BCB. Útil para consultar os dados mais recentes de qualquer indicador. Padrão: últimos 10 valores. Args: codigo: Código da série no SGS/BCB (ex: 433, 432, 3698). quantidade: Quantidade de valores (1 a 1000, padrão 10). Returns: Tabela com os últimos valores da série.
  - Parâmetros: `codigo` (integer; obrigatório); `quantidade` (integer; opcional); padrão 10.

### `bcb` — 8 tools

- **`bcb_olinda_focus_anual`** — Expectativas Focus anuais para um indicador. Args: indicador: Nome (ex: 'IPCA', 'Selic', 'PIB Total', 'Câmbio'). top: Número de pontos (padrão 15, máx 100).
  - Parâmetros: `indicador` (string; obrigatório); `top` (integer; opcional); padrão 15.
- **`bcb_olinda_focus_mensal`** — Expectativas Focus mensais (para IPCA, IGP-M, etc. — horizonte mensal). Args: indicador: Nome do indicador. top: Máximo de pontos.
  - Parâmetros: `indicador` (string; obrigatório); `top` (integer; opcional); padrão 15.
- **`bcb_olinda_focus_selic`** — Expectativas Focus para Selic por reunião do Copom (próximas reuniões).
  - Parâmetros: nenhum.
- **`bcb_olinda_listar_indicadores_focus`** — Catálogo dos indicadores disponíveis na pesquisa Focus.
  - Parâmetros: nenhum.
- **`bcb_olinda_listar_moedas_ptax`** — Lista todas as moedas com cotação PTAX disponível.
  - Parâmetros: nenhum.
- **`bcb_olinda_ptax_dolar`** — Cotação PTAX do dólar em uma data específica. Args: data: Data no formato MM-DD-YYYY (ex: '04-23-2026').
  - Parâmetros: `data` (string; obrigatório).
- **`bcb_olinda_ptax_dolar_periodo`** — Cotações PTAX do dólar em um período. Args: data_inicial: MM-DD-YYYY. data_final: MM-DD-YYYY.
  - Parâmetros: `data_final` (string; obrigatório); `data_inicial` (string; obrigatório).
- **`bcb_olinda_ptax_moeda`** — Cotação PTAX de uma moeda específica. Args: moeda: Sigla (ex: 'EUR', 'GBP', 'JPY'). data: MM-DD-YYYY.
  - Parâmetros: `data` (string; obrigatório); `moeda` (string; obrigatório).

### `bndes` — 4 tools

- **`bndes_buscar_datasets_bndes`** — Busca datasets no portal de dados abertos do BNDES. O BNDES disponibiliza 46 datasets com dados sobre financiamentos, desembolsos, exportações, instituições credenciadas e mais. Args: query: Termo de busca (ex: 'financiamento', 'exportação', 'desembolso'). limite: Máximo de resultados (padrão 10). Returns: Lista de datasets encontrados com título e descrição.
  - Parâmetros: `limite` (integer; opcional); padrão 10; `query` (string; obrigatório).
- **`bndes_consultar_operacoes_bndes`** — Consulta operações de financiamento do BNDES. Pesquisa no banco com 2.3M+ operações de financiamento (automáticas) ou 23K operações não-automáticas (com descrição de projeto). Args: uf: Sigla da UF (ex: SP, RJ, MG). Opcional. setor: Setor CNAE (ex: 'INDÚSTRIA DE TRANSFORMAÇÃO'). Opcional. porte: Porte do cliente (ex: 'MICRO', 'PEQUENA', 'MÉDIA', 'GRANDE'). Opcional. busca: Busca textual livre em todos os campos. Opcional. nao_automaticas: Se True, busca operações não-automáticas (com projeto). Padrão False. limite: Máximo de resultados (padrão 20, máximo 100). offset: Deslocamento para paginação. Padrão 0. Returns: Operações encontradas com cliente, valor, UF e setor.
  - Parâmetros: `busca` (object; opcional); padrão None; `limite` (integer; opcional); padrão 20; `nao_automaticas` (boolean; opcional); padrão False; `offset` (integer; opcional); padrão 0; `porte` (object; opcional); padrão None; `setor` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`bndes_detalhar_dataset_bndes`** — Detalha um dataset do BNDES com seus recursos disponíveis. Mostra metadados e lista de recursos (CSVs, PDFs) com IDs para consulta via datastore_search. Args: nome: Nome do dataset (ex: 'operacoes-financiamento', 'desembolsos'). Returns: Detalhes do dataset e lista de recursos.
  - Parâmetros: `nome` (string; obrigatório).
- **`bndes_listar_instituicoes_bndes`** — Lista instituições financeiras credenciadas pelo BNDES. Mostra os bancos e instituições autorizados a operar com recursos do BNDES em operações indiretas de financiamento. Returns: Lista de instituições credenciadas com CNPJ e site.
  - Parâmetros: nenhum.

### `bps` — 3 tools

- **`bps_buscar_catmat_bps`** — Busca preços por código CATMAT no BPS. O CATMAT (Catálogo de Materiais) é o código usado pelo governo para classificar materiais. Use este código para buscar preços específicos. Args: codigo_catmat: Código CATMAT do produto (ex: '267311', '269730'). limite: Máximo de registros a buscar (padrão 1000). offset: Deslocamento para paginação. Returns: Compras do produto CATMAT com preços e fornecedores.
  - Parâmetros: `codigo_catmat` (string; obrigatório); `limite` (integer; opcional); padrão 1000; `offset` (integer; opcional); padrão 0.
- **`bps_buscar_medicamento_bps`** — Busca preços de medicamentos por descrição no BPS. Pesquisa por palavra-chave na descrição CATMAT. Útil para comparar preços de um medicamento entre diferentes instituições e fornecedores. Args: descricao: Termo de busca na descrição do medicamento (ex: 'paracetamol', 'insulina', 'dipirona'). limite: Máximo de registros a buscar (padrão 1000). offset: Deslocamento para paginação. Returns: Compras encontradas para o medicamento com preços comparativos.
  - Parâmetros: `descricao` (string; obrigatório); `limite` (integer; opcional); padrão 1000; `offset` (integer; opcional); padrão 0.
- **`bps_consultar_precos_saude`** — Consulta compras registradas no Banco de Preços em Saúde (BPS). O BPS registra preços de medicamentos e dispositivos médicos comprados pelo governo em todas as esferas (federal, estadual, municipal). Retorna dados de compras com preço unitário, fornecedor e instituição. Args: limite: Máximo de registros (padrão 100, máximo 1000). offset: Deslocamento para paginação (padrão 0). Returns: Lista de compras com produto, preço, fornecedor e instituição.
  - Parâmetros: `limite` (integer; opcional); padrão 100; `offset` (integer; opcional); padrão 0.

### `brasilapi` — 16 tools

- **`brasilapi_buscar_ncm`** — Busca códigos NCM (Nomenclatura Comum do Mercosul) por descrição ou código. NCM é o código usado para classificar mercadorias em operações de comércio exterior e nota fiscal eletrônica. Args: busca: Texto de busca (descrição do produto ou código NCM parcial). Returns: Lista de códigos NCM encontrados.
  - Parâmetros: `busca` (string; obrigatório).
- **`brasilapi_buscar_veiculos_fipe`** — Busca modelos de veículos na tabela FIPE por tipo e marca. Use listar_marcas_fipe para obter o código da marca. Args: tipo_veiculo: Tipo de veículo: carros, caminhoes ou motos. codigo_marca: Código da marca (obtido de listar_marcas_fipe). Returns: Lista de modelos com preço FIPE.
  - Parâmetros: `codigo_marca` (string; obrigatório); `tipo_veiculo` (string; obrigatório).
- **`brasilapi_consultar_banco`** — Consulta dados de um banco específico pelo código. Args: codigo: Código do banco (ex: 1 para Banco do Brasil, 341 para Itaú). Returns: Dados completos do banco.
  - Parâmetros: `codigo` (integer; obrigatório).
- **`brasilapi_consultar_cep`** — Consulta endereço completo a partir de um CEP. Retorna logradouro, bairro, cidade e estado. Aceita CEP com ou sem hífen (ex: 01001-000 ou 01001000). Args: cep: CEP com 8 dígitos (ex: 01001000 ou 01001-000). Returns: Dados do endereço correspondente ao CEP.
  - Parâmetros: `cep` (string; obrigatório).
- **`brasilapi_consultar_cnpj`** — Consulta dados cadastrais de uma empresa pelo CNPJ. Retorna razão social, nome fantasia, situação cadastral, endereço, atividade econômica (CNAE) e capital social. Aceita CNPJ com ou sem formatação. Args: cnpj: CNPJ com 14 dígitos (ex: 00000000000191 ou 00.000.000/0001-91). Returns: Dados cadastrais da empresa.
  - Parâmetros: `cnpj` (string; obrigatório).
- **`brasilapi_consultar_cotacao`** — Consulta a cotação de uma moeda em relação ao Real (BRL) em uma data. Use listar_moedas para ver moedas disponíveis. Dados disponíveis a partir de 1984-11-28. Não é possível consultar datas futuras. Args: moeda: Símbolo da moeda (ex: USD, EUR, GBP). data: Data no formato YYYY-MM-DD (ex: 2024-01-15). Returns: Cotação de compra e venda da moeda.
  - Parâmetros: `data` (string; obrigatório); `moeda` (string; obrigatório).
- **`brasilapi_consultar_ddd`** — Consulta quais cidades e estado pertencem a um código DDD. Útil para identificar a localização geográfica de um número de telefone. Args: ddd: Código DDD com 2 dígitos (ex: 11, 21, 61). Returns: Estado e lista de cidades do DDD.
  - Parâmetros: `ddd` (string; obrigatório).
- **`brasilapi_consultar_feriados`** — Lista todos os feriados nacionais de um ano. Retorna data, nome e tipo de cada feriado. Args: ano: Ano com 4 dígitos (ex: 2024, 2025). Returns: Tabela com os feriados nacionais do ano.
  - Parâmetros: `ano` (integer; obrigatório).
- **`brasilapi_consultar_isbn`** — Consulta dados de um livro pelo ISBN. Busca em múltiplos provedores: CBL, Google Books, Mercado Editorial, Open Library. Args: isbn: ISBN-10 ou ISBN-13 (com ou sem hífens). Returns: Dados do livro (título, autor, editora, ano, páginas).
  - Parâmetros: `isbn` (string; obrigatório).
- **`brasilapi_consultar_pix_participantes`** — Lista todas as instituições participantes do sistema PIX. Retorna ISPB, nome e tipo de participação de cada instituição. Returns: Tabela com os participantes do PIX.
  - Parâmetros: nenhum.
- **`brasilapi_consultar_registro_br`** — Consulta a disponibilidade de um domínio .br no Registro.br. Args: dominio: Nome de domínio (ex: meusite.com.br). Returns: Status de disponibilidade do domínio.
  - Parâmetros: `dominio` (string; obrigatório).
- **`brasilapi_consultar_taxa`** — Consulta uma taxa ou índice oficial da economia brasileira. Taxas disponíveis: SELIC, CDI, IPCA, TR, INPC, IGP-M, entre outras. Args: sigla: Sigla da taxa (ex: SELIC, CDI, IPCA). Returns: Nome e valor atual da taxa.
  - Parâmetros: `sigla` (string; obrigatório).
- **`brasilapi_listar_bancos`** — Lista todos os bancos brasileiros registrados no Banco Central. Retorna código, nome e ISPB de cada banco. Útil para identificar bancos por código ou buscar informações bancárias. Returns: Tabela com todos os bancos brasileiros.
  - Parâmetros: nenhum.
- **`brasilapi_listar_marcas_fipe`** — Lista as marcas de veículos na tabela FIPE por tipo. Args: tipo_veiculo: Tipo de veículo: carros, caminhoes ou motos. Returns: Lista de marcas com nome e código para consulta de veículos.
  - Parâmetros: `tipo_veiculo` (string; obrigatório).
- **`brasilapi_listar_moedas`** — Lista todas as moedas disponíveis para consulta de câmbio. Retorna símbolo e nome de cada moeda para uso em consultar_cotacao. Returns: Tabela com as moedas disponíveis.
  - Parâmetros: nenhum.
- **`brasilapi_listar_tabelas_fipe`** — Lista as tabelas de referência FIPE disponíveis. A tabela mais recente é a primeira da lista. Use o código da tabela em listar_marcas_fipe para filtrar por período. Returns: Lista das tabelas de referência FIPE com código e mês.
  - Parâmetros: nenhum.

### `camara` — 13 tools

- **`camara_agenda_legislativa`** — Consulta a agenda legislativa da Câmara (sessões, audiências, reuniões). Args: data_inicio: Data inicial no formato AAAA-MM-DD. data_fim: Data final no formato AAAA-MM-DD. pagina: Página de resultados (padrão: 1). Returns: Tabela com eventos legislativos.
  - Parâmetros: `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`camara_buscar_comissoes`** — Busca comissões e órgãos legislativos da Câmara. Inclui comissões permanentes, temporárias, CPIs e outros órgãos. Args: sigla: Sigla da comissão (ex: CCJC, CFT, CESP). tipo: Código do tipo de órgão (ex: comissões permanentes). pagina: Página de resultados (padrão: 1). Returns: Tabela com comissões encontradas.
  - Parâmetros: `pagina` (integer; opcional); padrão 1; `sigla` (object; opcional); padrão None; `tipo` (object; opcional); padrão None.
- **`camara_buscar_deputado`** — Busca detalhes de um deputado federal pelo ID. Retorna informações completas como nome, partido, UF, email e foto. Args: deputado_id: ID do deputado na API da Câmara (ex: 204554). Returns: Perfil detalhado do deputado.
  - Parâmetros: `deputado_id` (integer; obrigatório).
- **`camara_buscar_proposicao`** — Busca proposições legislativas (PL, PEC, MPV, etc.). Permite filtrar por tipo, número, ano, palavras-chave na ementa ou pelo ID do deputado autor. Args: sigla_tipo: Tipo da proposição (ex: PL, PEC, MPV, PLP, PDL). numero: Número da proposição. ano: Ano da proposição. keywords: Palavras-chave para busca na ementa. id_deputado_autor: ID do deputado autor da proposição na Câmara. pagina: Página de resultados (padrão: 1). Returns: Tabela com proposições encontradas.
  - Parâmetros: `ano` (object; opcional); padrão None; `id_deputado_autor` (object; opcional); padrão None; `keywords` (object; opcional); padrão None; `numero` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `sigla_tipo` (object; opcional); padrão None.
- **`camara_buscar_votacao`** — Busca votações nominais em plenário ou comissões. Filtre por proposição específica ou por período de datas. Args: proposicao_id: ID da proposição para filtrar votações. data_inicio: Data inicial no formato AAAA-MM-DD. data_fim: Data final no formato AAAA-MM-DD. pagina: Página de resultados (padrão: 1). Returns: Tabela com votações encontradas.
  - Parâmetros: `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `proposicao_id` (object; opcional); padrão None.
- **`camara_consultar_gastos`** — Busca despesas da Câmara. Exemplos: 'deputado 74646, janeiro de 2024' ou 'ID 74646 ano 2024 mês 1'.
  - Parâmetros: `consulta` (string; obrigatório).
- **`camara_consultar_tramitacao`** — Consulta a tramitação de uma proposição legislativa. Mostra o histórico de tramitação incluindo despachos e órgãos. Args: proposicao_id: ID da proposição na API da Câmara. Returns: Lista de eventos de tramitação.
  - Parâmetros: `proposicao_id` (integer; obrigatório).
- **`camara_despesas_deputado`** — Consulta despesas de cota parlamentar (CEAP) de um deputado. Mostra gastos com alimentação, passagens, escritório, etc. Args: deputado_id: ID do deputado na API da Câmara. ano: Ano das despesas (ex: 2024). mes: Mês das despesas (1-12). pagina: Página de resultados (padrão: 1). Returns: Tabela com despesas do deputado.
  - Parâmetros: `ano` (object; opcional); padrão None; `deputado_id` (integer; obrigatório); `mes` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`camara_detalhar_proposicao`** — Detalha uma proposição legislativa pelo ID. Retorna informações completas: autor, ementa, situação, regime de tramitação e link para o inteiro teor. Use o ID obtido em ``buscar_proposicao``. Args: proposicao_id: ID da proposição na API da Câmara. Returns: Detalhes completos da proposição.
  - Parâmetros: `proposicao_id` (integer; obrigatório).
- **`camara_frentes_parlamentares`** — Lista frentes parlamentares da Câmara dos Deputados. Frentes parlamentares são associações suprapartidárias de deputados para promover legislação sobre temas específicos. Args: legislatura: ID da legislatura (ex: 57). Padrão: atual. pagina: Página de resultados (padrão: 1). Returns: Tabela com frentes parlamentares.
  - Parâmetros: `legislatura` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`camara_listar_deputados`** — Lista deputados federais em exercício com filtros opcionais. Consulta a API da Câmara dos Deputados para listar parlamentares da legislatura atual ou anteriores. Args: nome: Filtrar por nome do deputado (parcial). sigla_partido: Filtrar por partido (ex: PT, PL, PSDB). sigla_uf: Filtrar por UF (ex: SP, RJ, PI). legislatura: ID da legislatura (ex: 57 para 2023-2027). Padrão: atual. pagina: Página de resultados (padrão: 1). Returns: Tabela com deputados encontrados.
  - Parâmetros: `legislatura` (object; opcional); padrão None; `nome` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `sigla_partido` (object; opcional); padrão None; `sigla_uf` (object; opcional); padrão None.
- **`camara_perfil_deputado_completo`** — Retorna perfil parlamentar e dados públicos do gabinete de um deputado federal.
  - Parâmetros: `deputado_id` (integer; obrigatório).
- **`camara_votos_nominais`** — Consulta os votos nominais de uma votação específica. Mostra como cada deputado votou (Sim, Não, Abstenção, etc.). Args: votacao_id: ID da votação na API da Câmara. Returns: Tabela com votos individuais dos deputados.
  - Parâmetros: `votacao_id` (string; obrigatório).

### `compras` — 29 tools

- **`compras_contratosgovbr_consultar_contrato_id`** — Consulta um contrato específico pelo ID no Contratos.gov.br. Retorna dados completos do contrato: órgão, fornecedor, objeto, valores, vigência, modalidade e fundamento legal. Args: contrato_id: ID numérico do contrato no sistema Contratos.gov.br. Returns: Dados completos do contrato.
  - Parâmetros: `contrato_id` (integer; obrigatório).
- **`compras_contratosgovbr_consultar_empenhos_contrato`** — Lista empenhos (compromissos orçamentários) de um contrato. Empenhos representam a reserva de dotação orçamentária para pagamento do contrato. Mostra valores empenhados, liquidados e pagos. Args: contrato_id: ID numérico do contrato no Contratos.gov.br. Returns: Lista de empenhos vinculados ao contrato.
  - Parâmetros: `contrato_id` (integer; obrigatório).
- **`compras_contratosgovbr_consultar_faturas_contrato`** — Lista faturas (notas fiscais) de um contrato. Mostra as faturas emitidas pelo fornecedor, incluindo valor, glosas, juros, multas e situação de pagamento. Args: contrato_id: ID numérico do contrato no Contratos.gov.br. Returns: Lista de faturas do contrato.
  - Parâmetros: `contrato_id` (integer; obrigatório).
- **`compras_contratosgovbr_consultar_historico_contrato`** — Lista termos aditivos e apostilamentos de um contrato. Mostra o histórico de alterações contratuais: prorrogações, acréscimos, supressões e apostilamentos. Args: contrato_id: ID numérico do contrato no Contratos.gov.br. Returns: Histórico de alterações do contrato.
  - Parâmetros: `contrato_id` (integer; obrigatório).
- **`compras_contratosgovbr_consultar_itens_contrato`** — Lista itens (materiais e serviços) de um contrato. Retorna todos os itens contratados com descrição, quantidade, valor unitário e valor total. Args: contrato_id: ID numérico do contrato no Contratos.gov.br. Returns: Lista de itens do contrato.
  - Parâmetros: `contrato_id` (integer; obrigatório).
- **`compras_contratosgovbr_consultar_terceirizados_contrato`** — Lista trabalhadores terceirizados vinculados a um contrato. Retorna os postos de trabalho terceirizados com função, jornada, salário e custo para a administração. Args: contrato_id: ID numérico do contrato no Contratos.gov.br. Returns: Lista de terceirizados do contrato.
  - Parâmetros: `contrato_id` (integer; obrigatório).
- **`compras_contratosgovbr_listar_contratos_unidade`** — Lista contratos ativos de uma Unidade Gestora (UG) no Contratos.gov.br. Retorna todos os contratos ativos vinculados à UG informada, com dados de fornecedor, objeto, valor e vigência. A API Contratos.gov.br cobre contratos federais gerenciados a partir de 2021. Args: unidade_codigo: Código da Unidade Gestora (UG/UASG) — ex: 110161. Returns: Lista de contratos ativos da UG com dados resumidos.
  - Parâmetros: `unidade_codigo` (integer; obrigatório).
- **`compras_dadosabertos_buscar_contratos`** — Busca contratos no Compras.gov.br (Dados Abertos). Consulta contratos federais por período de vigência. Inclui dados completos: órgão, fornecedor, objeto, valor e prazo. Args: data_vigencia_inicial_min: Início da vigência mínima YYYY-MM-DD (obrigatório). data_vigencia_inicial_max: Início da vigência máxima YYYY-MM-DD (obrigatório). codigo_orgao: Código do órgão (opcional). ni_fornecedor: CNPJ/CPF do fornecedor (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de contratos encontrados.
  - Parâmetros: `codigo_orgao` (object; opcional); padrão None; `data_vigencia_inicial_max` (string; obrigatório); `data_vigencia_inicial_min` (string; obrigatório); `ni_fornecedor` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`compras_dadosabertos_buscar_dispensas`** — Busca compras sem licitação (dispensas e inexigibilidades). Dispensas são compras realizadas sem processo licitatório, conforme previsão legal (art. 24 da Lei 8.666/93 ou art. 75 da Lei 14.133/2021). Args: ano_aviso: Ano do aviso de dispensa (obrigatório, ex: 2020). co_uasg: Código UASG do órgão (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de compras sem licitação encontradas.
  - Parâmetros: `ano_aviso` (integer; obrigatório); `co_uasg` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`compras_dadosabertos_buscar_licitacoes`** — Busca licitações no sistema legado SIASG/ComprasNet (até 2020). Pesquisa licitações federais por período de publicação. Dados históricos do SIASG (Sistema Integrado de Administração de Serviços Gerais). Args: data_publicacao_inicial: Data início YYYY-MM-DD (obrigatório). data_publicacao_final: Data fim YYYY-MM-DD (obrigatório). uasg: Código UASG do órgão (opcional). modalidade: Código da modalidade (1=Convite, 2=Tomada de preço, 3=Concorrência, 5=Pregão, 6=Dispensa, 7=Inexigibilidade). pagina: Página de resultados (padrão 1). Returns: Lista de licitações encontradas com objeto, valor e situação.
  - Parâmetros: `data_publicacao_final` (string; obrigatório); `data_publicacao_inicial` (string; obrigatório); `modalidade` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `uasg` (object; opcional); padrão None.
- **`compras_dadosabertos_buscar_material_catmat`** — Busca itens no catálogo CATMAT (materiais do governo federal). O CATMAT é o Catálogo de Materiais usado pelo governo federal para classificar e padronizar a aquisição de materiais (bens). Args: descricao: Descrição do material (opcional). codigo_grupo: Código do grupo CATMAT (opcional, ex: 70=TIC, 65=Saúde). codigo_classe: Código da classe CATMAT (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de materiais encontrados no catálogo.
  - Parâmetros: `codigo_classe` (object; opcional); padrão None; `codigo_grupo` (object; opcional); padrão None; `descricao` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`compras_dadosabertos_buscar_pregoes`** — Busca pregões eletrônicos no SIASG/ComprasNet. Pregões são a modalidade mais utilizada para aquisição de bens e serviços comuns pelo governo federal. Args: data_edital_inicial: Data início do edital YYYY-MM-DD (obrigatório). data_edital_final: Data fim do edital YYYY-MM-DD (obrigatório). co_uasg: Código UASG do órgão (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de pregões encontrados.
  - Parâmetros: `co_uasg` (object; opcional); padrão None; `data_edital_final` (string; obrigatório); `data_edital_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`compras_dadosabertos_buscar_servico_catser`** — Busca itens no catálogo CATSER (serviços do governo federal). O CATSER é o Catálogo de Serviços usado pelo governo federal para classificar e padronizar a contratação de serviços. Args: codigo_servico: Código do serviço CATSER (opcional). codigo_grupo: Código do grupo CATSER (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de serviços encontrados no catálogo.
  - Parâmetros: `codigo_grupo` (object; opcional); padrão None; `codigo_servico` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`compras_dadosabertos_buscar_uasg`** — Busca UASGs (Unidades Administrativas de Serviços Gerais). UASGs são as unidades do governo federal que realizam compras. Use esta ferramenta para encontrar o código UASG de um órgão e filtrar buscas. Args: codigo_uasg: Código da UASG (opcional). sigla_uf: Sigla da UF (ex: SP, RJ, DF) (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de UASGs encontradas.
  - Parâmetros: `codigo_uasg` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `sigla_uf` (object; opcional); padrão None.
- **`compras_dadosabertos_consultar_fornecedor`** — Consulta fornecedores cadastrados no Compras.gov.br. Busca dados de fornecedores que participam de licitações federais. Pelo menos um filtro (CNPJ ou CPF) deve ser informado. Args: cnpj: CNPJ do fornecedor (opcional). cpf: CPF do fornecedor pessoa física (opcional). pagina: Página de resultados (padrão 1). Returns: Dados do fornecedor encontrado.
  - Parâmetros: `cnpj` (object; opcional); padrão None; `cpf` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1.
- **`compras_pncp_buscar_atas`** — Busca atas de registro de preço no PNCP por período de vigência. Atas de registro de preço são documentos que registram preços praticados em licitações para aquisições futuras. A busca filtra por período de vigência (não por data de publicação). IMPORTANTE: A API PNCP não suporta busca textual. O parâmetro 'texto' filtra os resultados localmente. Args: data_inicial: Data inicial no formato YYYYMMDD (ex: 20250101). Também aceita YYYY-MM-DD ou DD/MM/YYYY. data_final: Data final no formato YYYYMMDD (ex: 20250331). Máximo de 365 dias entre as datas. texto: Filtro textual local (opcional). Filtra por objeto, órgão ou fornecedor APÓS buscar os resultados da API. cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de atas de registro de preço encontradas.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1; `texto` (object; opcional); padrão None.
- **`compras_pncp_buscar_atas_atualizadas`** — Busca atas de registro de preço atualizadas no PNCP por período. Diferente de buscar_atas (que filtra por vigência), esta tool filtra pela data de última atualização da ata. Args: data_inicial: Data inicial de atualização, formato YYYYMMDD. data_final: Data final de atualização, formato YYYYMMDD. Máximo de 365 dias. cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de atas atualizadas no período.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`compras_pncp_buscar_contratacoes`** — Busca licitações e contratações públicas no PNCP por período e modalidade. Pesquisa no Portal Nacional de Contratações Públicas (Lei 14.133/2021). Cobre contratações federais, estaduais e municipais. IMPORTANTE: A API PNCP não suporta busca textual. O parâmetro 'texto' filtra os resultados localmente após a consulta. Args: data_inicial: Data inicial no formato YYYYMMDD (ex: 20250101). Também aceita YYYY-MM-DD ou DD/MM/YYYY. data_final: Data final no formato YYYYMMDD (ex: 20250331). Máximo de 365 dias entre as datas. modalidade: Código da modalidade de contratação (obrigatório). Principais: 6=Pregão Eletrônico, 8=Dispensa, 9=Inexigibilidade, 4=Concorrência Eletrônica, 12=Credenciamento. Use o resource 'data://modalidades' para ver todos os códigos. texto: Filtro textual local (opcional). Filtra por objeto, órgão ou fornecedor APÓS buscar os resultados da API. uf: UF do órgão contratante (ex: SP, RJ, DF). Opcional. cnpj_orgao: CNPJ do órgão contratante (opcional). modo_disputa: Código do modo de disputa (opcional). 1=Aberto, 2=Fechado, 3=Aberto-Fechado, 4=Dispensa com Disputa. pagina: Página de resultados (padrão 1). Returns: Lista de contratações encontradas com objeto, valor e situação.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `modalidade` (integer; obrigatório); `modo_disputa` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `texto` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`compras_pncp_buscar_contratacoes_abertas`** — Busca licitações com prazo de proposta aberto no PNCP. Retorna contratações cujo período de submissão de propostas ainda não encerrou até a data informada. Útil para fornecedores encontrarem oportunidades de participação. Args: data_final: Data limite para propostas abertas, formato YYYYMMDD. Também aceita YYYY-MM-DD ou DD/MM/YYYY. texto: Filtro textual local (opcional). Filtra por objeto ou órgão. modalidade: Código da modalidade (opcional). Ex: 6=Pregão Eletrônico. uf: UF do órgão contratante (ex: SP, RJ). Opcional. cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de contratações com propostas abertas.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `modalidade` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `texto` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`compras_pncp_buscar_contratacoes_atualizadas`** — Busca contratações atualizadas no PNCP por período de atualização. Diferente de buscar_contratacoes (que filtra por data de publicação), esta tool filtra pela data de última atualização global da contratação. Útil para acompanhar mudanças em processos já publicados. Args: data_inicial: Data inicial de atualização, formato YYYYMMDD. data_final: Data final de atualização, formato YYYYMMDD. Máximo de 365 dias. modalidade: Código da modalidade de contratação (obrigatório). texto: Filtro textual local (opcional). uf: UF do órgão contratante (opcional). cnpj_orgao: CNPJ do órgão contratante (opcional). modo_disputa: Código do modo de disputa (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de contratações atualizadas no período.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `modalidade` (integer; obrigatório); `modo_disputa` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `texto` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`compras_pncp_buscar_contratos`** — Busca contratos públicos no PNCP por período. Retorna contratos publicados no Portal Nacional de Contratações Públicas. IMPORTANTE: A API PNCP não suporta busca textual em contratos. O parâmetro 'texto' filtra os resultados localmente. Args: data_inicial: Data inicial no formato YYYYMMDD (ex: 20250101). Também aceita YYYY-MM-DD ou DD/MM/YYYY. data_final: Data final no formato YYYYMMDD (ex: 20250331). Máximo de 365 dias entre as datas. texto: Filtro textual local (opcional). Filtra por objeto, órgão ou fornecedor APÓS buscar os resultados da API. cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de contratos encontrados.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1; `texto` (object; opcional); padrão None.
- **`compras_pncp_buscar_contratos_atualizados`** — Busca contratos atualizados no PNCP por período de atualização. Diferente de buscar_contratos (que filtra por data de publicação), esta tool filtra pela data de última atualização do contrato. Args: data_inicial: Data inicial de atualização, formato YYYYMMDD. data_final: Data final de atualização, formato YYYYMMDD. Máximo de 365 dias. texto: Filtro textual local (opcional). cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de contratos atualizados no período.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1; `texto` (object; opcional); padrão None.
- **`compras_pncp_buscar_instrumentos_cobranca`** — Busca instrumentos de cobrança (notas fiscais) no PNCP. Retorna notas fiscais e outros instrumentos de cobrança vinculados a contratos públicos, por data de inclusão no sistema. Args: data_inicial: Data inicial de inclusão, formato YYYYMMDD. data_final: Data final de inclusão, formato YYYYMMDD. Máximo de 365 dias. tipo: Tipo de instrumento de cobrança (opcional). cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de instrumentos de cobrança encontrados.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1; `tipo` (object; opcional); padrão None.
- **`compras_pncp_buscar_pca`** — Busca Planos de Contratações Anuais (PCA) no PNCP. O PCA é o documento que os órgãos públicos elaboram anualmente listando todas as contratações previstas para o exercício (Lei 14.133/2021). Args: ano: Ano do PCA (ex: 2025, 2026). codigo_classificacao: Código de classificação superior (padrão "0"). pagina: Página de resultados (padrão 1). Returns: Lista de PCAs encontrados.
  - Parâmetros: `ano` (integer; obrigatório); `codigo_classificacao` (string; opcional); padrão 0; `pagina` (integer; opcional); padrão 1.
- **`compras_pncp_buscar_pca_atualizacao`** — Busca PCAs atualizados no PNCP por período de atualização. Retorna Planos de Contratações Anuais que foram atualizados no período. Args: data_inicial: Data inicial de atualização, formato YYYYMMDD. data_final: Data final de atualização, formato YYYYMMDD. Máximo de 365 dias. cnpj_orgao: CNPJ do órgão contratante (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de PCAs atualizados no período.
  - Parâmetros: `cnpj_orgao` (object; opcional); padrão None; `data_final` (string; obrigatório); `data_inicial` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`compras_pncp_buscar_pca_usuario`** — Busca itens de PCA por usuário responsável no PNCP. Retorna itens do Plano de Contratações Anual associados a um usuário específico do sistema. Args: ano: Ano do PCA (ex: 2025, 2026). id_usuario: ID do usuário no sistema PNCP. cnpj_orgao: CNPJ do órgão contratante (opcional). codigo_classificacao: Código de classificação superior (opcional). pagina: Página de resultados (padrão 1). Returns: Lista de PCAs do usuário.
  - Parâmetros: `ano` (integer; obrigatório); `cnpj_orgao` (object; opcional); padrão None; `codigo_classificacao` (object; opcional); padrão None; `id_usuario` (integer; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`compras_pncp_consultar_contratacao_detalhe`** — Consulta detalhes de uma contratação específica no PNCP. Busca uma contratação individual usando o CNPJ do órgão, ano e número sequencial. Útil quando se conhece o identificador exato da contratação. Args: cnpj: CNPJ do órgão contratante. ano: Ano da compra. sequencial: Número sequencial da compra no ano. Returns: Detalhes da contratação.
  - Parâmetros: `ano` (integer; obrigatório); `cnpj` (string; obrigatório); `sequencial` (integer; obrigatório).
- **`compras_pncp_consultar_fornecedor`** — Consulta informações de um fornecedor de contratações públicas pelo CNPJ. Retorna dados cadastrais do fornecedor no PNCP (Portal Nacional de Contratações Públicas). Args: cnpj: CNPJ do fornecedor (com ou sem formatação). Returns: Dados do fornecedor encontrado.
  - Parâmetros: `cnpj` (string; obrigatório).
- **`compras_pncp_consultar_orgao`** — Consulta um órgão contratante no PNCP pelo CNPJ. Retorna dados cadastrais do órgão público que realiza contratações. Útil para verificar informações de um órgão antes de filtrar contratações, contratos ou atas. NOTA: A API PNCP só permite consulta por CNPJ exato. Para descobrir o CNPJ de um órgão, use a tool de buscar_contratacoes e observe o campo orgao_cnpj nos resultados. Args: cnpj: CNPJ do órgão contratante (14 dígitos, com ou sem formatação). Returns: Dados cadastrais do órgão encontrado.
  - Parâmetros: `cnpj` (string; obrigatório).

### `denasus` — 5 tools

- **`denasus_buscar_auditorias`** — Busca atividades de auditoria do DENASUS (Departamento Nacional de Auditoria do SUS). Consulta atividades de auditoria finalizadas do Sistema Nacional de Auditoria. Os dados são obtidos da página pública do gov.br. Args: uf: Sigla do estado para filtrar (ex: "SP", "RJ"). Opcional. palavra_chave: Palavra-chave para filtrar nos títulos. Opcional. Returns: Tabela com atividades de auditoria encontradas.
  - Parâmetros: `palavra_chave` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`denasus_informacoes_sna`** — Retorna informações sobre o Sistema Nacional de Auditoria do SUS (SNA). Apresenta a estrutura, competências, base legal e contatos do DENASUS e do Sistema Nacional de Auditoria. Returns: Informações detalhadas sobre o SNA/DENASUS.
  - Parâmetros: nenhum.
- **`denasus_listar_planos`** — Lista planos anuais de auditoria interna do DENASUS. Os planos de auditoria definem as ações de controle interno previstas para cada exercício pelo Sistema Nacional de Auditoria. Returns: Tabela com planos de auditoria e links para PDFs.
  - Parâmetros: nenhum.
- **`denasus_listar_relatorios_anuais`** — Lista relatórios anuais de atividades do DENASUS. Retorna os relatórios consolidados do Departamento Nacional de Auditoria do SUS, com links para PDFs quando disponíveis. Returns: Tabela com relatórios anuais e links.
  - Parâmetros: nenhum.
- **`denasus_verificar_municipio`** — Verifica se um município ou hospital foi alvo de auditoria do DENASUS. Busca nas atividades de auditoria publicadas por referências ao município. Args: municipio: Nome do município (ex: "Teresina", "São Paulo"). uf: Sigla do estado para refinar a busca (ex: "PI", "SP"). Opcional. Returns: Resultado da verificação com auditorias encontradas.
  - Parâmetros: `municipio` (string; obrigatório); `uf` (object; opcional); padrão None.

### `defesa_civil` — 1 tool

- **`defesa_civil_consultar_desastres_s2id`** — Agrega os dados informados no S2ID por intervalo de anos, UF, município e tipologia de desastre. Sem período, usa 2021–2025 (últimos cinco anos disponíveis). A base histórica vai de 1991 a 2025; contabiliza linhas/municípios, protocolos distintos, danos humanos e situação no S2ID. Esses registros não equivalem automaticamente a reconhecimentos federais nem a alertas vigentes. Fonte: conjunto Dados Informados do S2ID e Atlas Digital de Desastres do MIDR. Args: `ano_inicio`, `ano_fim` (1991–2025), `uf` (sigla), `municipio` (busca parcial) e `desastre` (busca parcial).
  - Parâmetros: `ano_fim` (integer; opcional); `ano_inicio` (integer; opcional); `desastre` (string; opcional); `municipio` (string; opcional); `uf` (string; opcional).

### `diario` — 11 tools

- **`diario_oficial_buscar_cidades`** — Busca municípios disponíveis no Querido Diário pelo nome. Retorna os códigos IBGE necessários para filtrar buscas por território. Args: nome: Nome (ou parte do nome) da cidade. Returns: Lista de cidades encontradas com código IBGE.
  - Parâmetros: `nome` (string; obrigatório).
- **`diario_oficial_buscar_diario_unificado`** — Busca em diários oficiais federais E municipais simultaneamente. Combina resultados do DOU (federal) e do Querido Diário (municipal) em uma única resposta. Ideal para rastrear a cadeia regulatória: lei federal -> regulamentação -> aplicação municipal. Args: texto: Termo de busca (empresa, CNPJ, lei, assunto). escopo: "federal" (só DOU), "municipal" (só QD), ou "ambos" (padrão). territorio_id: Código IBGE do município para filtrar QD (opcional). data_inicio: Data inicial YYYY-MM-DD (opcional). data_fim: Data final YYYY-MM-DD (opcional). Returns: Resultados combinados de DOU + Querido Diário.
  - Parâmetros: `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `escopo` (string; opcional); padrão ambos; `territorio_id` (object; opcional); padrão None; `texto` (string; obrigatório).
- **`diario_oficial_buscar_diarios`** — Busca em diários oficiais municipais por texto livre. Pesquisa full-text em diários oficiais de 5.000+ municípios brasileiros. Útil para encontrar menções a empresas, pessoas, contratos, licitações, nomeações, exonerações e atos administrativos. Args: texto: Termo de busca (nome de empresa, CNPJ, pessoa, palavra-chave). territorio_id: Código IBGE do município (opcional, ex: 3550308 para São Paulo). data_inicio: Data inicial no formato YYYY-MM-DD (opcional). data_fim: Data final no formato YYYY-MM-DD (opcional). pagina: Página de resultados (0-indexada, padrão 0). busca_exata: Se True, busca termo exato. Se False, busca flexível (padrão True). ordenar_por: "relevance" (padrão) ou "descending_date" para mais recentes primeiro. Returns: Lista de diários oficiais com trechos relevantes.
  - Parâmetros: `busca_exata` (boolean; opcional); padrão True; `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `ordenar_por` (string; opcional); padrão relevance; `pagina` (integer; opcional); padrão 0; `territorio_id` (object; opcional); padrão None; `texto` (string; obrigatório).
- **`diario_oficial_buscar_diarios_regiao`** — Busca em diários oficiais de múltiplos municípios de uma região. Permite buscar simultaneamente em todas as capitais cobertas, filtrar por UF, ou buscar só nas capitais. Ideal para pesquisas regionais como "licitações no Nordeste" ou "contratos nas capitais do Sul". Args: texto: Termo de busca (empresa, CNPJ, palavra-chave). uf: Sigla da UF para filtrar (ex: SP, RJ, BA). Opcional. capitais_apenas: Se True, busca apenas nas capitais cobertas (padrão False). data_inicio: Data inicial YYYY-MM-DD (opcional). data_fim: Data final YYYY-MM-DD (opcional). Returns: Resultados agregados de múltiplos municípios.
  - Parâmetros: `capitais_apenas` (boolean; opcional); padrão False; `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `texto` (string; obrigatório); `uf` (object; opcional); padrão None.
- **`diario_oficial_dou_buscar`** — Busca publicações no Diário Oficial da União (federal). Pesquisa em atos oficiais federais: leis, decretos, portarias, nomeações, licitações, contratos e demais atos de todos os poderes e órgãos do governo federal. Args: termo: Texto para buscar (nome, CNPJ, assunto, número de lei). secao: Seção do DOU — SECAO_1, SECAO_2, SECAO_3, EDICAO_EXTRA, TODOS. periodo: Período — DIA, SEMANA, MES, ANO. orgao: Nome do órgão publicador (opcional, ex: "Ministério da Saúde"). tipo: Tipo de publicação (opcional, ex: "Portaria", "Decreto"). campo: Campo de busca — TUDO, TITULO, CONTEUDO. pagina: Página de resultados (0-indexada). Returns: Lista de publicações do DOU com resumo e metadados.
  - Parâmetros: `campo` (string; opcional); padrão TUDO; `orgao` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 0; `periodo` (string; opcional); padrão MES; `secao` (string; opcional); padrão TODOS; `termo` (string; obrigatório); `tipo` (object; opcional); padrão None.
- **`diario_oficial_dou_buscar_avancado`** — Busca avançada no DOU com todos os filtros combinados. Permite combinar texto, seção, órgão, tipo de publicação, campo de busca e intervalo de datas para buscas precisas no DOU. Args: termo: Texto para buscar (pode ser vazio para listar por filtros). secao: Seção do DOU — SECAO_1, SECAO_2, SECAO_3, EDICAO_EXTRA, TODOS. orgao: Nome do órgão publicador (opcional). tipo: Tipo de publicação (opcional, ex: "Portaria", "Decreto"). campo: Campo de busca — TUDO, TITULO, CONTEUDO. data_inicio: Data inicial YYYY-MM-DD (opcional). data_fim: Data final YYYY-MM-DD (opcional). pagina: Página de resultados (0-indexada). Returns: Publicações filtradas com metadados completos.
  - Parâmetros: `campo` (string; opcional); padrão TUDO; `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `orgao` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 0; `secao` (string; opcional); padrão TODOS; `termo` (string; opcional); padrão ; `tipo` (object; opcional); padrão None.
- **`diario_oficial_dou_buscar_por_orgao`** — Busca publicações de um órgão específico no DOU. Lista todos os atos publicados por um órgão federal em um período. Útil para monitorar atividade de ministérios, agências e autarquias. Args: orgao: Nome do órgão (ex: "Ministério da Saúde", "IBAMA", "ANVISA"). periodo: Período — DIA, SEMANA, MES, ANO. secao: Seção do DOU (SECAO_1, SECAO_2, SECAO_3, TODOS). Returns: Publicações do órgão no período.
  - Parâmetros: `orgao` (string; obrigatório); `periodo` (string; opcional); padrão MES; `secao` (string; opcional); padrão TODOS.
- **`diario_oficial_dou_edicao_do_dia`** — Lista publicações de uma edição do DOU por data e seção. Retorna todas as publicações de um dia específico, útil para monitoramento diário do DOU. Args: data: Data da edição no formato YYYY-MM-DD. secao: Seção do DOU (SECAO_1, SECAO_2, SECAO_3, TODOS). Returns: Lista de publicações da edição.
  - Parâmetros: `data` (string; obrigatório); `secao` (string; opcional); padrão TODOS.
- **`diario_oficial_dou_ler_publicacao`** — Lê o conteúdo completo de uma publicação do DOU. Use o url_titulo retornado pela busca (dou_buscar) para ler o texto integral de uma publicação específica. Args: url_titulo: Identificador da publicação (campo url_titulo da busca). Returns: Conteúdo completo da publicação com metadados.
  - Parâmetros: `url_titulo` (string; obrigatório).
- **`diario_oficial_listar_diarios_recentes`** — Lista publicações recentes de um município sem termo de busca. Retorna os diários oficiais mais recentes de um município específico, sem necessidade de informar um termo de busca. Útil para acompanhar as publicações do dia ou da semana. Args: territorio_id: Código IBGE do município (ex: 3550308 para São Paulo). data_inicio: Data inicial YYYY-MM-DD (opcional). data_fim: Data final YYYY-MM-DD (opcional). Returns: Lista de diários recentes com data e edição.
  - Parâmetros: `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `territorio_id` (string; obrigatório).
- **`diario_oficial_listar_territorios`** — Lista todos os municípios com diários oficiais no Querido Diário. Retorna a lista completa de territórios disponíveis para busca. Use o código IBGE retornado para filtrar buscas em buscar_diarios. Returns: Lista de municípios disponíveis com código IBGE e UF.
  - Parâmetros: nenhum.

### `executar` — 1 tools

- **`executar_lote`** — Executa múltiplas tools em uma única chamada, em paralelo. Use esta tool para evitar chamadas sequenciais quando precisar de dados de várias fontes ou de vários anos/parâmetros ao mesmo tempo. Cada consulta deve ter o nome completo da tool (com namespace, ex: "camara_buscar_proposicao") e seus argumentos. Args: consultas: Lista de consultas. Cada item é um objeto com: - "tool": nome completo da tool (ex: "camara_despesas_deputado") - "args": objeto com os argumentos da tool Exemplo: [ {"tool": "camara_despesas_deputado", "args": {"deputado_id": 204554, "ano": 2024}}, {"tool": "camara_despesas_deputado", "args": {"deputado_id": 204554, "ano": 2023}} ]
  - Parâmetros: `consultas` (array; obrigatório).

### `farmacia` — 8 tools

- **`farmacia_popular_buscar_farmacias`** — Busca farmácias credenciadas ao Programa Farmácia Popular por município ou UF. Retorna farmácias ativas cadastradas no CNES que podem participar do programa. Use o código IBGE do município ou da UF para filtrar. Args: codigo_municipio: Código IBGE do município (ex: "355030" para São Paulo). codigo_uf: Código IBGE do estado (ex: "35" para SP). limit: Número máximo de resultados (padrão: 20, máximo: 100). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com farmácias encontradas.
  - Parâmetros: `codigo_municipio` (object; opcional); padrão None; `codigo_uf` (object; opcional); padrão None; `limit` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0.
- **`farmacia_popular_buscar_por_indicacao`** — Busca medicamentos gratuitos por indicação terapêutica (doença/condição). Exemplos de indicações: "hipertensão", "diabetes", "asma", "glaucoma", "contracepção", "osteoporose", "parkinson", "rinite", "dislipidemia". Args: indicacao: Nome da doença ou condição (ex: "diabetes", "hipertensão"). Returns: Tabela com medicamentos gratuitos para a indicação informada.
  - Parâmetros: `indicacao` (string; obrigatório).
- **`farmacia_popular_estatisticas_programa`** — Retorna estatísticas consolidadas do Programa Farmácia Popular. Mostra o total de medicamentos, indicações terapêuticas cobertas e a distribuição de medicamentos por indicação. Returns: Resumo estatístico do programa.
  - Parâmetros: nenhum.
- **`farmacia_popular_farmacia_mais_proxima`** — Busca farmácias credenciadas ao Farmácia Popular em um município. Retorna as farmácias do programa mais próximas, ordenadas por nome. Use o código IBGE do município para filtrar. Args: codigo_municipio: Código IBGE do município (ex: "355030" para São Paulo). limit: Número máximo de farmácias (padrão: 10). Returns: Lista das farmácias credenciadas no município.
  - Parâmetros: `codigo_municipio` (string; obrigatório); `limit` (integer; opcional); padrão 10.
- **`farmacia_popular_listar_medicamentos`** — Lista todos os medicamentos disponíveis no Programa Farmácia Popular. Retorna a lista completa de medicamentos gratuitos organizados por indicação terapêutica. Desde fevereiro de 2023, todos os medicamentos do programa são 100% gratuitos. Returns: Tabela com todos os medicamentos do programa.
  - Parâmetros: nenhum.
- **`farmacia_popular_municipios_atendidos`** — Lista municípios com farmácias credenciadas ao Farmácia Popular em uma UF. Busca farmácias por estado e agrupa por município, mostrando quantas farmácias credenciadas existem em cada cidade. Args: codigo_uf: Código IBGE do estado (ex: "35" para SP, "33" para RJ). limit: Número máximo de farmácias a consultar (padrão: 50). Returns: Tabela de municípios com quantidade de farmácias credenciadas.
  - Parâmetros: `codigo_uf` (string; obrigatório); `limit` (integer; opcional); padrão 50.
- **`farmacia_popular_verificar_elegibilidade`** — Informa os requisitos para retirar medicamentos no Farmácia Popular. Retorna os documentos necessários, regras de elegibilidade e informações sobre validade da receita. Útil para orientar cidadãos sobre como acessar o programa. Returns: Informações sobre elegibilidade e documentação necessária.
  - Parâmetros: nenhum.
- **`farmacia_popular_verificar_medicamento`** — Verifica se um medicamento está disponível no Programa Farmácia Popular. Busca pelo nome comercial ou princípio ativo. Se encontrado, mostra detalhes como apresentação, indicação terapêutica e se é gratuito. Args: nome: Nome do medicamento ou princípio ativo (ex: "losartana", "metformina"). Returns: Informações do medicamento ou aviso de que não está na lista.
  - Parâmetros: `nome` (string; obrigatório).

### `fnde` — 4 tools

- **`fnde_consultar_fundeb_matriculas`** — Consulta matrículas ponderadas do FUNDEB por ano, UF e município. O FUNDEB (Fundo de Manutenção e Desenvolvimento da Educação Básica) distribui recursos com base nas matrículas. Esta tool retorna dados de matrículas por tipo de ensino, rede, carga horária e localização. Dados disponíveis: 2017-2018. Args: ano: Ano do Censo Escolar (ex: 2017, 2018). Se omitido, retorna todos. uf: Sigla da UF com 2 letras (ex: SP, RJ, MG). Se omitido, todas. municipio: Nome parcial do município para busca. Se omitido, todos. limite: Máximo de registros a retornar (padrão: 50, máximo: 1000). Returns: Tabela com matrículas FUNDEB por município, tipo de ensino e localização.
  - Parâmetros: `ano` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50; `municipio` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`fnde_consultar_pnae_alunos`** — Consulta alunos atendidos pelo PNAE (Programa Nacional de Alimentação Escolar). O PNAE garante alimentação escolar a todos os alunos da educação básica pública. Esta tool retorna a quantidade de alunos atendidos por estado, município e etapa de ensino. Dados disponíveis: 1999 a 2022. Args: ano: Ano de referência como texto (ex: "2022", "2020"). Se omitido, todos. estado: Sigla da UF com 2 letras (ex: SP, BA). Se omitido, todos. municipio: Nome parcial do município para busca. Se omitido, todos. limite: Máximo de registros a retornar (padrão: 50, máximo: 1000). Returns: Tabela com alunos atendidos pelo PNAE por município e etapa de ensino.
  - Parâmetros: `ano` (object; opcional); padrão None; `estado` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50; `municipio` (object; opcional); padrão None.
- **`fnde_consultar_pnate_transporte`** — Consulta alunos atendidos pelo PNATE (transporte escolar). O PNATE (Programa Nacional de Apoio ao Transporte do Escolar) repassa recursos para transporte de alunos da educação básica rural. Retorna a quantidade de alunos por UF, município e entidade executora. Args: uf: Sigla da UF com 2 letras (ex: SP, AM). Se omitido, todas. municipio: Nome parcial do município para busca. Se omitido, todos. limite: Máximo de registros a retornar (padrão: 50, máximo: 1000). Returns: Tabela com alunos atendidos pelo PNATE por município.
  - Parâmetros: `limite` (integer; opcional); padrão 50; `municipio` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`fnde_consultar_pnld_livros`** — Consulta livros didáticos distribuídos pelo PNLD. O PNLD (Programa Nacional do Livro e do Material Didático) distribui livros didáticos e materiais pedagógicos para escolas públicas. Retorna dados de distribuição por editora, título, quantidade e custo. Args: ano: Ano do programa (ex: "2019", "2020"). Se omitido, todos. editora: Nome parcial da editora. Se omitido, todas. titulo: Texto parcial do título do livro. Se omitido, todos. limite: Máximo de registros a retornar (padrão: 50, máximo: 1000). Returns: Tabela com livros distribuídos, quantidades e custos.
  - Parâmetros: `ano` (object; opcional); padrão None; `editora` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50; `titulo` (object; opcional); padrão None.

### `forum` — 4 tools

- **`forum_seguranca_buscar_por_tema_seguranca`** — Busca publicações dentro de uma comunidade temática específica do FBSP. Permite filtrar publicações por tema (ex: buscar dentro de "Atlas da Violência" ou "Anuário Brasileiro de Segurança Pública"). Use listar_temas_seguranca para obter os UUIDs das comunidades. Args: comunidade_uuid: UUID da comunidade (ex: 'd044c00f-7c26-4249-8da4-336e953fe557'). query: Termo de busca dentro da comunidade (opcional, vazio retorna todos). limite: Máximo de resultados por página (padrão 10, máximo 50). pagina: Número da página (começa em 0). Returns: Publicações da comunidade com título, autores e data.
  - Parâmetros: `comunidade_uuid` (string; obrigatório); `limite` (integer; opcional); padrão 10; `pagina` (integer; opcional); padrão 0; `query` (string; opcional); padrão .
- **`forum_seguranca_buscar_publicacoes_seguranca`** — Busca publicações no repositório do Fórum Brasileiro de Segurança Pública. Pesquisa em 236+ publicações sobre segurança pública, violência, criminalidade, sistema prisional, policiamento e temas relacionados. Args: query: Termo de busca (ex: 'feminicídio', 'homicídio', 'policial', 'anuário'). limite: Máximo de resultados por página (padrão 10, máximo 50). pagina: Número da página (começa em 0). Returns: Lista de publicações encontradas com título, autores e data.
  - Parâmetros: `limite` (integer; opcional); padrão 10; `pagina` (integer; opcional); padrão 0; `query` (string; obrigatório).
- **`forum_seguranca_detalhar_publicacao_seguranca`** — Detalha uma publicação do repositório do FBSP por UUID. Mostra informações completas: título, autores, resumo, data de publicação, assuntos/palavras-chave e link para acesso. Args: uuid: UUID da publicação (obtido via buscar_publicacoes_seguranca). Returns: Detalhes completos da publicação.
  - Parâmetros: `uuid` (string; obrigatório).
- **`forum_seguranca_listar_temas_seguranca`** — Lista as comunidades temáticas do Fórum Brasileiro de Segurança Pública. Mostra os 15 temas de pesquisa organizados no repositório (Atlas da Violência, Anuário, Sistema Prisional, etc.) com contagem de publicações. Returns: Lista de comunidades temáticas com UUID e quantidade de itens.
  - Parâmetros: nenhum.

### `governadores` — 4 tools

- **`governadores_consultar_governador`** — Detalhe do governador de uma UF. Args: uf: Sigla da UF (ex: 'SP', 'RJ', 'DF').
  - Parâmetros: `uf` (string; obrigatório).
- **`governadores_governadores_por_partido`** — Lista governadores filtrados por sigla partidária. Args: partido_sigla: Sigla do partido (ex: 'PT', 'PL', 'PP', 'MDB').
  - Parâmetros: `partido_sigla` (string; obrigatório).
- **`governadores_listar_governadores`** — Lista todos os 27 governadores em exercício (26 estados + DF).
  - Parâmetros: nenhum.
- **`governadores_resumo_por_partido`** — Distribuição dos 27 governadores por partido (contagem).
  - Parâmetros: nenhum.

### `ibama` — 4 tools

- **`ibama_buscar_datasets_ibama`** — Busca datasets IBAMA por palavra-chave. Args: termo: Palavra-chave (ex: 'infração', 'multa', 'desmatamento'). limite: Máximo (padrão 20, máx 100).
  - Parâmetros: `limite` (integer; opcional); padrão 20; `termo` (string; obrigatório).
- **`ibama_datasets_chave_ibama`** — Datasets IBAMA mais usados (curadoria).
  - Parâmetros: nenhum.
- **`ibama_detalhe_dataset_ibama`** — Detalhe de um dataset IBAMA + URLs para download. Args: package_id: Nome do package (ex: 'fiscalizacao-auto-de-infracao').
  - Parâmetros: `package_id` (string; obrigatório).
- **`ibama_listar_datasets_ibama`** — Lista datasets do portal IBAMA. Args: filtro: Substring de filtro. limite: Máximo (padrão 50, máx 500).
  - Parâmetros: `filtro` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50.

### `ibge` — 9 tools

- **`ibge_buscar_cnae`** — Busca informações da CNAE (Classificação Nacional de Atividades Econômicas). Se um código é informado, retorna a hierarquia completa da subclasse (seção → divisão → grupo → classe → subclasse) com lista de atividades. Sem código, lista todas as 21 seções da CNAE. Útil para classificar empresas e entender atividades econômicas. Args: codigo: Código CNAE da subclasse (ex: "6201501" para desenvolvimento de software, "9430800" para defesa de direitos). Opcional. Returns: Hierarquia CNAE ou lista de seções.
  - Parâmetros: `codigo` (object; opcional); padrão None.
- **`ibge_buscar_municipios`** — Busca todos os municípios de um estado pela sigla da UF. Retorna a lista de municípios com código IBGE e nome. O Brasil tem ~5.570 municípios distribuídos em 27 UFs. Args: uf: Sigla do estado com 2 letras (ex: SP, RJ, PI, BA). Returns: Lista de municípios do estado.
  - Parâmetros: `uf` (string; obrigatório).
- **`ibge_consultar_agregado`** — Consulta dados agregados de pesquisas do IBGE (população, PIB, PIB per capita e área territorial) e devolve o período em cada linha mais o link HTML da tabela primária IBGE/SIDRA. O padrão consulta somente o período mais recente (`periodos=-1`); use `-6` ou anos específicos para séries históricas. Para outros agregados, informe agregado_id e variavel_id. Args: indicador: populacao, pib, pib_per_capita ou area_territorial. agregado_id: ID do agregado (usado sem indicador). variavel_id: ID da variável dentro do agregado. nivel: pais, regiao, estado ou municipio. localidade: Código IBGE ou "all". periodos: Períodos (padrão "-1", série histórica como "-6" ou "2020|2021"). Returns: tabela com período, localidade, valor e URL da fonte.
  - Parâmetros: `agregado_id` (integer; opcional); padrão 0; `indicador` (string; opcional); padrão ; `localidade` (string; opcional); padrão all; `nivel` (string; opcional); padrão estado; `periodos` (string; opcional); padrão -1; `variavel_id` (integer; opcional); padrão 0.
- **`ibge_consultar_nome`** — Consulta a frequência de um nome ao longo das décadas no Brasil. Dados do Censo Demográfico do IBGE. Mostra quantas pessoas foram registradas com esse nome em cada período de 10 anos (de 1930 até 2010). Args: nome: Nome a consultar (ex: João, Maria, Pedro). Returns: Evolução da frequência do nome por década.
  - Parâmetros: `nome` (string; obrigatório).
- **`ibge_listar_estados`** — Lista todos os 27 estados brasileiros com sigla, nome e região. Consulta dados geográficos do IBGE. Útil para obter siglas de UF, nomes de estados e suas regiões. Returns: Tabela com todos os estados brasileiros.
  - Parâmetros: nenhum.
- **`ibge_listar_pesquisas`** — Lista as pesquisas e agregados disponíveis no IBGE. Retorna os IDs de pesquisa e agregados que podem ser usados com a tool consultar_agregado(). Útil para descobrir quais dados estatísticos estão disponíveis. Returns: Lista de pesquisas com seus agregados.
  - Parâmetros: nenhum.
- **`ibge_listar_regioes`** — Lista as 5 macro-regiões do Brasil. Regiões: Norte, Nordeste, Centro-Oeste, Sudeste, Sul. Returns: Tabela com as regiões brasileiras.
  - Parâmetros: nenhum.
- **`ibge_obter_malha`** — Obtém metadados geográficos de uma região do Brasil. Retorna centroide, área territorial, bounding box e URL para download do GeoJSON da malha. Aceita código IBGE de estado, município ou região. Args: codigo: Código IBGE da região (ex: "35" para SP, "3550308" para São Paulo capital, "3" para região Sudeste, "BR" para Brasil). Returns: Metadados geográficos da região.
  - Parâmetros: `codigo` (string; obrigatório).
- **`ibge_ranking_nomes`** — Mostra o ranking dos nomes mais populares do Brasil. Dados do Censo Demográfico do IBGE. Pode filtrar por estado ou município (usando o código IBGE) e por sexo. Args: localidade: Código IBGE do estado ou município (opcional). Ex: "33" para RJ, "3550308" para São Paulo capital. sexo: Filtrar por sexo: "M" para masculino, "F" para feminino (opcional). Returns: Ranking dos nomes mais frequentes.
  - Parâmetros: `localidade` (object; opcional); padrão None; `sexo` (object; opcional); padrão None.

### `imunizacao` — 10 tools

- **`imunizacao_buscar_datasets_pni`** — Busca datasets do Programa Nacional de Imunizações no OpenDataSUS. Pesquisa no portal CKAN por datasets de vacinação, doses aplicadas, cobertura vacinal e outros dados do PNI. Args: query: Palavra-chave (ex: "imunização", "doses aplicadas", "PNI"). limite: Número máximo de resultados (padrão: 10). Returns: Tabela com datasets encontrados.
  - Parâmetros: `limite` (integer; opcional); padrão 10; `query` (string; opcional); padrão imunização PNI.
- **`imunizacao_buscar_vacinacao`** — Busca registros individuais de vacinação no Elasticsearch público do PNI. Acessa o índice público de imunização do Ministério da Saúde com dados anonimizados de vacinação (principalmente Covid-19 e rotina). Args: uf: Sigla da UF (ex: "SP", "PI"). Opcional. municipio: Nome do município. Opcional. vacina: Nome da vacina (ex: "Covid-19", "Influenza"). Opcional. dose: Descrição da dose (ex: "1ª Dose", "Reforço"). Opcional. limite: Número máximo de registros (padrão: 20). Returns: Tabela com registros de vacinação encontrados.
  - Parâmetros: `dose` (object; opcional); padrão None; `limite` (integer; opcional); padrão 20; `municipio` (object; opcional); padrão None; `uf` (object; opcional); padrão None; `vacina` (object; opcional); padrão None.
- **`imunizacao_calendario_vacinacao`** — Retorna o Calendário Nacional de Vacinação do SUS completo. Mostra todas as vacinas organizadas por grupo (criança, adolescente, adulto/idoso, gestante), com doses, idades e doenças prevenidas. Returns: Calendário completo com todas as vacinas do SUS.
  - Parâmetros: nenhum.
- **`imunizacao_consultar_doses_dataset`** — Consulta dados de um dataset PNI específico no OpenDataSUS. Primeiro obtém os recursos do dataset, depois consulta o DataStore do primeiro recurso disponível. Args: dataset_id: Nome (slug) do dataset PNI (ex: do output de buscar_datasets_pni). query: Busca textual nos registros. Opcional. limite: Número máximo de registros (padrão: 20). Returns: Tabela com registros do dataset.
  - Parâmetros: `dataset_id` (string; obrigatório); `limite` (integer; opcional); padrão 20; `query` (object; opcional); padrão None.
- **`imunizacao_consultar_vacina`** — Consulta detalhes de uma vacina específica do SUS. Busca por sigla (ex: "BCG", "Penta") ou nome (ex: "hepatite", "meningocócica"). Retorna indicação, doses, faixa etária, via de administração e doenças prevenidas. Args: nome: Sigla ou nome da vacina (ex: "BCG", "tríplice viral", "HPV"). Returns: Detalhes completos da vacina.
  - Parâmetros: `nome` (string; obrigatório).
- **`imunizacao_estatisticas_por_faixa_etaria`** — Estatísticas de vacinação por faixa etária em uma localidade. Agrega registros de vacinação pelo sexo biológico do paciente como proxy para distribuição demográfica. Args: uf: Sigla da UF (ex: "SP"). Opcional. municipio_ibge: Código IBGE do município. Opcional. Returns: Tabela com total de doses por faixa etária.
  - Parâmetros: `municipio_ibge` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`imunizacao_estatisticas_por_vacina`** — Estatísticas de doses aplicadas por tipo de vacina em uma localidade. Usa agregação do Elasticsearch para contar doses por vacina. Filtros por UF e/ou código IBGE do município. Args: uf: Sigla da UF (ex: "SP", "RJ"). Opcional. municipio_ibge: Código IBGE do município (ex: "220040"). Opcional. Returns: Tabela com total de doses por vacina.
  - Parâmetros: `municipio_ibge` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`imunizacao_listar_vacinas_sus`** — Lista todas as vacinas disponíveis no SUS pelo Programa Nacional de Imunizações. Retorna a lista completa de vacinas do calendário nacional, incluindo sigla, nome, número de doses e via de administração. Returns: Tabela com todas as vacinas do SUS.
  - Parâmetros: nenhum.
- **`imunizacao_metas_cobertura`** — Mostra as metas de cobertura vacinal definidas pelo Ministério da Saúde. Cada vacina tem uma meta mínima de cobertura (% da população-alvo vacinada). Metas abaixo de 95% indicam risco de surtos de doenças prevenidas. Returns: Tabela com metas de cobertura por vacina.
  - Parâmetros: nenhum.
- **`imunizacao_verificar_esquema_vacinal`** — Verifica quais vacinas uma pessoa deveria ter tomado conforme sua idade. Consulta o calendário nacional e lista todas as vacinas recomendadas até a idade informada, com número de doses e detalhes. Args: idade: Idade em anos completos (ex: 4, 12, 65). Returns: Lista de vacinas recomendadas para a idade.
  - Parâmetros: `idade` (integer; obrigatório).

### `inep` — 4 tools

- **`inep_consultar_ideb`** — Gera URLs para download dos resultados do IDEB. O IDEB (Índice de Desenvolvimento da Educação Básica) é o principal indicador de qualidade da educação básica brasileira (escala 0-10). Combina desempenho no SAEB com taxas de aprovação. O INEP não possui API REST. Esta tool gera as URLs oficiais para download dos arquivos XLSX com os resultados. Args: ano: Ano IDEB (bienal: 2005, 2007, ..., 2023). Se omitido, último disponível (2023). etapa: Etapa de ensino. Opções: "anos_iniciais" (1º-5º ano), "anos_finais" (6º-9º ano), "ensino_medio". Se omitido, todas. nivel: Nível de agregação. Opções: "brasil" (nacional), "regioes_ufs" (por estado), "municipios", "escolas". Se omitido, retorna brasil e regioes_ufs. Returns: Lista de URLs para download dos arquivos IDEB em XLSX.
  - Parâmetros: `ano` (object; opcional); padrão None; `etapa` (object; opcional); padrão None; `nivel` (object; opcional); padrão None.
- **`inep_gerar_url_download_inep`** — Gera a URL de download para um dataset específico de microdados INEP. Use a tool listar_microdados_inep para ver os datasets e anos disponíveis. Args: dataset: Código do dataset. Opções: "censo_escolar", "enem", "saeb", "censo_superior", "enade", "encceja". ano: Ano dos microdados (ex: 2023). Returns: URL direta para download do arquivo ZIP dos microdados.
  - Parâmetros: `ano` (integer; obrigatório); `dataset` (string; obrigatório).
- **`inep_listar_indicadores_educacionais`** — Lista os indicadores educacionais calculados pelo INEP. O INEP calcula anualmente 7 indicadores educacionais derivados do Censo Escolar, com granularidade por escola, município e UF. São a base para análises de qualidade da educação básica. Returns: Lista de indicadores com nome e descrição do que cada um mede.
  - Parâmetros: nenhum.
- **`inep_listar_microdados_inep`** — Lista todos os datasets de microdados do INEP disponíveis para download. O INEP publica microdados completos de todas as avaliações e censos educacionais em formato CSV comprimido (ZIP). Inclui: Censo Escolar, ENEM, SAEB, Censo da Educação Superior, ENADE e ENCCEJA. Cada dataset tem múltiplos anos disponíveis. Use a tool gerar_url_download_inep para obter a URL de um ano específico. Returns: Catálogo de microdados INEP com nome, descrição, frequência e anos disponíveis.
  - Parâmetros: nenhum.

### `inpe` — 4 tools

As rotas legadas de Queimadas e TerraBrasilis retornavam HTTP 404. O adaptador local consulta os CSVs diários oficiais do Programa Queimadas e o WFS atual do TerraBrasilis. Focos aceitam períodos de até 7 dias; DETER usa as camadas públicas para Amazônia e Cerrado, com janela padrão de 12 meses; PRODES agrupa área por bioma, UF e classe a partir das feições anuais (ano padrão: ano completo anterior). As saídas são compactas para Telegram e incluem links oficiais. O WFS PRODES não oferece recorte municipal nessa integração.

- **`inpe_alertas_deter`** — Consulta até 20 alertas públicos/anônimos do DETER via WFS TerraBrasilis. Camadas públicas disponíveis neste MCP: Amazônia e Cerrado; padrão: últimos 12 meses. A camada pública pode não conter alertas de acesso restrito. Args: bioma (Amazônia ou Cerrado, opcional), estado (sigla UF, opcional), data_inicio e data_fim (YYYY-MM-DD, opcionais). Returns: lista compacta com data da imagem, município, UF, classe, área municipal e satélite.
  - Parâmetros: `bioma` (object; opcional); padrão None; `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `estado` (object; opcional); padrão None.
- **`inpe_buscar_focos_queimadas`** — Busca focos nos CSVs diários oficiais do INPE. Args: estado (sigla UF), data_inicio/data_fim (YYYY-MM-DD; janela máxima de 7 dias), satelite e limite (1–100, padrão 50). Sem datas, consulta o CSV diário mais recente. Horários em UTC. Returns: lista compacta com local, data, coordenadas, satélite, bioma, risco e FRP.
  - Parâmetros: `data_fim` (object; opcional); padrão None; `data_inicio` (object; opcional); padrão None; `estado` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50; `satelite` (object; opcional); padrão None.
- **`inpe_consultar_desmatamento`** — Consulta polígonos anuais PRODES por WFS e soma área por bioma, UF e classe. Biomas: Amazônia, Cerrado, Mata Atlântica, Caatinga, Pampa e Pantanal. Ano padrão: ano completo anterior. Args: bioma, estado (sigla UF) e ano (opcionais). Returns: resumo de áreas em km²; a fonte não fornece recorte municipal neste MCP.
  - Parâmetros: `ano` (object; opcional); padrão None; `bioma` (object; opcional); padrão None; `estado` (object; opcional); padrão None.
- **`inpe_dados_satelite`** — Lista os satélites com registros no CSV diário mais recente de focos de fogo do INPE. Não representa o catálogo completo de sensores. Returns: lista de satélites e link do arquivo-fonte.
  - Parâmetros: nenhum.

### `ipeadata` — 5 tools

- **`ipeadata_buscar_serie`** — Busca séries IPEADATA pelo **início** do nome (prefixo exato, case-sensitive). Use para descobrir o ``SERCODIGO`` de uma série antes de consultar valores. Exemplo: termo='IPCA' retorna apenas séries cujo nome começa com 'IPCA'. Limitação da API: IPEADATA OData rejeita ``contains()`` — só ``startswith()``. Para buscas amplas, use ``series_populares()`` primeiro. Args: termo: Prefixo exato do nome da série (case-sensitive). limite: Máximo de resultados (padrão 30, máx 100).
  - Parâmetros: `limite` (integer; opcional); padrão 30; `termo` (string; obrigatório).
- **`ipeadata_metadados_serie`** — Retorna metadados detalhados de uma série IPEADATA. Args: codigo: SERCODIGO (ex: 'PRECOS12_IPCA12').
  - Parâmetros: `codigo` (string; obrigatório).
- **`ipeadata_series_populares`** — Lista séries IPEADATA de uso mais frequente (catálogo curado, offline).
  - Parâmetros: nenhum.
- **`ipeadata_ultimo_valor`** — Retorna apenas o último valor disponível da série. Útil para painéis/dashboards que precisam só do ponto mais recente. Args: codigo: SERCODIGO.
  - Parâmetros: `codigo` (string; obrigatório).
- **`ipeadata_valores_serie`** — Retorna valores históricos de uma série IPEADATA (mais recentes primeiro). Args: codigo: SERCODIGO. limite: Máximo de pontos (padrão 60 ≈ 5 anos mensais, máx 1000).
  - Parâmetros: `codigo` (string; obrigatório); `limite` (integer; opcional); padrão 60.

### `jurisprudencia` — 6 tools

- **`jurisprudencia_buscar_informativos`** — Busca informativos de jurisprudência dos tribunais superiores. Informativos são resumos periódicos das decisões mais relevantes. Atualmente busca via acórdãos com filtro por informativo. Args: tribunal: Tribunal (stf, stj, tst). Default: stf. query: Termos de busca (opcional). Returns: Lista de decisões relevantes dos informativos.
  - Parâmetros: `query` (object; opcional); padrão None; `tribunal` (string; opcional); padrão stf.
- **`jurisprudencia_buscar_jurisprudencia_stf`** — Busca jurisprudência do STF por ementa, tema ou termos jurídicos. Em indisponibilidade da API informa isso e aponta o portal oficial, sem afirmar que não existem decisões. Args: query, pagina (default: 1), tamanho (default: 10).
  - Parâmetros: `pagina` (integer; opcional); padrão 1; `query` (string; obrigatório); `tamanho` (integer; opcional); padrão 10.
- **`jurisprudencia_buscar_jurisprudencia_stj`** — Busca jurisprudência do STJ via SCON. Em indisponibilidade da API informa isso e aponta o portal oficial, sem afirmar que não existem decisões. Args: query, pagina (default: 1), tamanho (default: 10).
  - Parâmetros: `pagina` (integer; opcional); padrão 1; `query` (string; obrigatório); `tamanho` (integer; opcional); padrão 10.
- **`jurisprudencia_buscar_jurisprudencia_tst`** — Busca jurisprudência no Tribunal Superior do Trabalho (TST). Pesquisa acórdãos do TST por ementa ou termos trabalhistas. Suporta aspas para expressão exata. Exemplos: "horas extras", "dano moral trabalhista", "FGTS". Args: query: Termos de busca. pagina: Página de resultados (default: 1). tamanho: Resultados por página (default: 10). Returns: Lista de acórdãos com ementa, relator e data.
  - Parâmetros: `pagina` (integer; opcional); padrão 1; `query` (string; obrigatório); `tamanho` (integer; opcional); padrão 10.
- **`jurisprudencia_buscar_repercussao_geral`** — Busca temas de repercussão geral do STF. Repercussão geral são temas que o STF reconhece como relevantes e cuja decisão se aplica a todos os processos similares. Args: query: Busca por texto no tema (opcional). tema: Número do tema específico (opcional). Returns: Lista de temas com tese fixada e situação.
  - Parâmetros: `query` (object; opcional); padrão None; `tema` (object; opcional); padrão None.
- **`jurisprudencia_buscar_sumulas`** — Busca súmulas do STF (incluindo vinculantes). Em indisponibilidade da API aponta o portal oficial sem informar falso zero. Args: tribunal (stf), query opcional.
  - Parâmetros: `query` (object; opcional); padrão None; `tribunal` (string; opcional); padrão stf.

### `listar` — 2 tools

- **`listar_datasets_disponiveis`** — Lista os datasets locais (ADR-004) disponíveis e seu estado de cache. Features em ``datasets/`` dependem de cache local em DuckDB e só aparecem quando listadas em ``MCP_BRASIL_DATASETS``. Esta tool reporta **todos** os datasets registrados no projeto (ativos e inativos), com tamanho aproximado, fonte, e se o cache local já foi baixado. Returns: Tabela markdown com id, habilitado, cached, linhas, tamanho, fonte.
  - Parâmetros: nenhum.
- **`listar_features`** — Lista todas as features (APIs) disponíveis no mcp-brasil. Use esta tool para saber quais APIs governamentais estão conectadas e quais tools cada uma oferece. Returns: Resumo das features ativas com descrição e status de autenticação.
  - Parâmetros: nenhum.

### `datasets` — 90 tools locais habilitadas

Estas ferramentas consultam bases públicas locais em DuckDB, carregadas sob demanda e persistidas em `.hermes-docker/mcp-brasil-datasets`. Leia o schema vivo antes de cada consulta; filtros de categorias devem usar valores retornados por `*_valores_distintos_*`. O tamanho listado é estimado e downloads podem demorar. Respostas no Telegram: no máximo 10 linhas em bullets compactos, com período e fonte oficial; não mostre JSON nem erro técnico. O Telegram transforma tabelas Markdown em grupos de linhas, então priorize três campos por linha.

- **ANAC pontualidade (5):** `anac_pontualidade_info_anac_pontualidade`, `anac_pontualidade_ranking_empresas_atraso`, `anac_pontualidade_rotas_mais_atrasadas`, `anac_pontualidade_pontualidade_aeroporto_partida`, `anac_pontualidade_consultar_voo_pontualidade`. Fonte: [ANAC — dados abertos](https://sistemas.anac.gov.br/dadosabertos/).
- **ANAC RAB (6):** `anac_rab_info_anac_rab`, `anac_rab_consultar_aeronave`, `anac_rab_aeronaves_por_operador`, `anac_rab_top_fabricantes`, `anac_rab_aeronaves_por_uf`, `anac_rab_valores_distintos_rab`. Fonte: [ANAC — dados abertos](https://sistemas.anac.gov.br/dadosabertos/).
- **ANAC tarifas (6):** `anac_tarifas_info_anac_tarifas`, `anac_tarifas_preco_medio_rota`, `anac_tarifas_preco_por_empresa`, `anac_tarifas_top_rotas_caras`, `anac_tarifas_evolucao_preco_empresa`, `anac_tarifas_valores_distintos_tarifas`. Cache depende do script oficial `scripts/refresh_anac_tarifas.py` e Playwright; o runtime atual não contém o módulo `playwright`, então informe a limitação sem declarar consulta operacional. Fonte: [ANAC — Tarifas aéreas domésticas](https://www.anac.gov.br/acesso-a-informacao/dados-abertos/areas-de-atuacao/voos-e-operacoes-aereas/tarifas-aereas-domesticas).
- **ANAC VRA (6):** `anac_vra_info_anac_vra`, `anac_vra_voos_empresa`, `anac_vra_pontualidade_aeroporto`, `anac_vra_top_rotas`, `anac_vra_ranking_empresas`, `anac_vra_top_justificativas`. A correção local no bootstrap usa UTF-8 e o padrão de arquivo publicado pela ANAC; cache validado com 987.024 linhas. Fonte: [ANAC — VRA](https://sistemas.anac.gov.br/dadosabertos/Voos%20e%20opera%C3%A7%C3%B5es%20a%C3%A9reas/Voo%20Regular%20Ativo%20%28VRA%29/).
- **ANP preços (7):** `anp_precos_info_anp_precos`, `anp_precos_valores_distintos_anp`, `anp_precos_precos_por_municipio`, `anp_precos_media_preco_uf`, `anp_precos_media_preco_por_bandeira`, `anp_precos_top_postos_caros`, `anp_precos_refrescar_anp_precos`. Use valores exatos de produto (ex.: `GASOLINA`); fonte: [ANP — dados abertos](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos).
- **CVM fundos (6):** `cvm_fundos_info_cvm_fundos`, `cvm_fundos_valores_distintos_cvm`, `cvm_fundos_buscar_fundo`, `cvm_fundos_detalhe_fundo`, `cvm_fundos_top_fundos_por_pl`, `cvm_fundos_refrescar_cvm_fundos`. Fonte: [CVM — dados abertos](https://dados.cvm.gov.br/).
- **INEP Censo Escolar (7):** `inep_censo_escolar_info_censo_escolar`, `inep_censo_escolar_valores_distintos_censo`, `inep_censo_escolar_buscar_escolas`, `inep_censo_escolar_escola_detalhe`, `inep_censo_escolar_resumo_uf`, `inep_censo_escolar_top_municipios_por_escolas`, `inep_censo_escolar_refrescar_censo_escolar`. Cache não carregou: origem falhou em TLS. Fonte: [INEP — microdados](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados).
- **INEP ENEM (6):** `inep_enem_info_enem`, `inep_enem_valores_distintos_enem`, `inep_enem_media_notas_uf`, `inep_enem_media_notas_por_grupo`, `inep_enem_top_municipios_por_media`, `inep_enem_refrescar_enem`. Dataset ~2,5 GB; cache não carregou por falha de certificado TLS. Fonte: [INEP — microdados](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados).
- **ISP-RJ (6):** `isp_rj_info_isp_rj`, `isp_rj_valores_distintos_isp`, `isp_rj_indicadores_municipio`, `isp_rj_ranking_municipios`, `isp_rj_serie_temporal`, `isp_rj_refrescar_isp_rj`. O indicador deve usar o valor enumerado devolvido por `isp_rj_valores_distintos_isp` (ex.: `hom_doloso`). Fonte: [ISP-RJ — dados abertos](https://www.ispdados.rj.gov.br/).
- **SPU SIAPA (8):** `spu_siapa_info_spu_siapa`, `spu_siapa_valores_distintos_siapa`, `spu_siapa_buscar_imoveis_siapa`, `spu_siapa_resumo_regime_siapa`, `spu_siapa_resumo_conceituacao_siapa`, `spu_siapa_resumo_uf_siapa`, `spu_siapa_top_municipios_siapa`, `spu_siapa_refrescar_spu_siapa`. Origem retornou 403; não trate como resultado vazio. Fonte: [SPU/MGI — arquivo de dados](https://drive.spu.gestao.gov.br/index.php/s/fMLLrXK5FFjteaj/download).
- **TSE bens (5):** `tse_bens_info_tse_bens`, `tse_bens_buscar_bens_candidato`, `tse_bens_top_patrimonios_cargo`, `tse_bens_resumo_patrimonio_partido`, `tse_bens_resumo_tipos_bens`.
- **TSE candidatos (8):** `tse_candidatos_info_tse_candidatos`, `tse_candidatos_valores_distintos_candidatos`, `tse_candidatos_buscar_candidatos`, `tse_candidatos_resumo_cargo_partido`, `tse_candidatos_resumo_perfil_eleitos`, `tse_candidatos_top_municipios_candidatos`, `tse_candidatos_ranking_anual_eleitos`, `tse_candidatos_refrescar_tse_candidatos`.
- **TSE FEFC (4):** `tse_fefc_info_tse_fefc`, `tse_fefc_fefc_por_partido`, `tse_fefc_fefc_por_partido_genero`, `tse_fefc_valores_distintos_fefc`.
- **TSE redes sociais (4):** `tse_redes_sociais_info_tse_redes_sociais`, `tse_redes_sociais_redes_do_candidato`, `tse_redes_sociais_redes_por_partido`, `tse_redes_sociais_top_redes_por_ano`.
- **TSE votação (6):** `tse_votacao_info_tse_votacao`, `tse_votacao_votos_candidato`, `tse_votacao_top_votados_cargo`, `tse_votacao_ranking_municipio`, `tse_votacao_evolucao_partido`, `tse_votacao_soma_votos_uf`. Cache validado com 28,6 milhões de linhas. Omita `uf` para ranking nacional; `uf='BR'` é inválido. Fontes oficiais: [TSE — Dados abertos](https://dadosabertos.tse.jus.br/).

### `mj` — 4 tools

- **`mj_buscar_datasets_mj`** — Busca datasets MJ por palavra-chave. Args: termo: Palavra-chave (ex: 'armas', 'prisional', 'sinesp'). limite: Máximo (padrão 20, máx 100).
  - Parâmetros: `limite` (integer; opcional); padrão 20; `termo` (string; obrigatório).
- **`mj_datasets_chave_mj`** — Lista curada dos datasets MJ mais importantes (offline).
  - Parâmetros: nenhum.
- **`mj_detalhe_dataset_mj`** — Detalhe completo de um dataset MJ + URLs dos recursos. Args: package_id: Nome do package (ex: 'sistema-nacional-de-estatisticas-de-seguranca-publica').
  - Parâmetros: `package_id` (string; obrigatório).
- **`mj_listar_datasets_mj`** — Lista datasets do portal do Ministério da Justiça. Args: filtro: Substring para filtrar. limite: Máximo (padrão 50, máx 500).
  - Parâmetros: `filtro` (object; opcional); padrão None; `limite` (integer; opcional); padrão 50.

### `noticias` — 4 tools

- **`noticias_buscar_noticias`** — Filtra notícias de uma fonte por termo no título ou descrição. Args: fonte: Chave da fonte. termo: Palavra-chave a buscar (case-insensitive). limite: Máximo (padrão 20).
  - Parâmetros: `fonte` (string; obrigatório); `limite` (integer; opcional); padrão 20; `termo` (string; obrigatório).
- **`noticias_listar_fontes`** — Lista todas as fontes RSS disponíveis, agrupadas por categoria.
  - Parâmetros: nenhum.
- **`noticias_resumo_politica`** — Resumo consolidado das últimas notícias políticas (Câmara + Senado + Agência Brasil). Args: limite_por_fonte: Itens por fonte (padrão 5, máx 20).
  - Parâmetros: `limite_por_fonte` (integer; opcional); padrão 5.
- **`noticias_ultimas_noticias`** — Últimas notícias de uma fonte RSS. Args: fonte: Chave da fonte (veja ``listar_fontes``). Ex: 'camara_ultimas', 'senado_ultimas', 'agencia_brasil_politica'. limite: Máximo de itens (padrão 20, máx 100).
  - Parâmetros: `fonte` (string; obrigatório); `limite` (integer; opcional); padrão 20.

### `opendatasus` — 7 tools

- **`opendatasus_buscar_com_filtro`** — Busca registros no DataStore filtrando por um campo específico. Útil para filtrar dados por UF, município, ano, etc. Args: resource_id: UUID do recurso DataStore. campo: Nome do campo para filtrar (ex: "uf", "municipio", "ano"). valor: Valor exato do filtro (ex: "SP", "2024"). limite: Número máximo de registros (padrão: 20). Returns: Tabela com registros filtrados.
  - Parâmetros: `campo` (string; obrigatório); `limite` (integer; opcional); padrão 20; `resource_id` (string; obrigatório); `valor` (string; obrigatório).
- **`opendatasus_buscar_datasets`** — Busca datasets no portal OpenDataSUS por palavra-chave. O OpenDataSUS é o portal de dados abertos do SUS com datasets sobre hospitais, leitos, vacinação, epidemiologia, qualidade da água e mais. Args: query: Palavra-chave para busca (ex: "vacinação", "leitos", "srag"). limite: Número máximo de resultados (padrão: 10). Returns: Tabela com datasets encontrados.
  - Parâmetros: `limite` (integer; opcional); padrão 10; `query` (string; obrigatório).
- **`opendatasus_consultar_datastore`** — Consulta registros de um recurso DataStore no OpenDataSUS. Permite acessar dados tabulares de datasets que possuem DataStore ativado. Use detalhar_dataset primeiro para obter o resource_id. Args: resource_id: UUID do recurso (obtido via detalhar_dataset). query: Busca textual nos registros (opcional). limite: Número máximo de registros (padrão: 20). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com registros encontrados.
  - Parâmetros: `limite` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0; `query` (object; opcional); padrão None; `resource_id` (string; obrigatório).
- **`opendatasus_consultar_srag`** — Consulta dados de SRAG (Síndrome Respiratória Aguda Grave) no OpenDataSUS. Acessa diretamente o dataset SRAG sem necessidade de buscar o resource_id manualmente. Permite filtrar por UF e ano epidemiológico. Args: uf: Sigla da UF para filtrar (ex: "SP", "RJ"). Opcional. ano: Ano epidemiológico (ex: "2024"). Opcional. limite: Número máximo de registros (padrão: 20). Returns: Tabela com registros de SRAG.
  - Parâmetros: `ano` (object; opcional); padrão None; `limite` (integer; opcional); padrão 20; `uf` (object; opcional); padrão None.
- **`opendatasus_consultar_vacinacao`** — Consulta dados de vacinação contra Covid-19 no OpenDataSUS. Acessa diretamente o dataset de vacinação sem necessidade de buscar o resource_id manualmente. Filtros por UF e município são opcionais. Args: uf: Sigla da UF para filtrar (ex: "SP", "RJ"). Opcional. municipio: Nome do município para filtrar. Opcional. limite: Número máximo de registros (padrão: 20). Returns: Tabela com registros de vacinação.
  - Parâmetros: `limite` (integer; opcional); padrão 20; `municipio` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`opendatasus_detalhar_dataset`** — Detalha um dataset específico do OpenDataSUS. Mostra título, descrição, tags, recursos (arquivos) disponíveis e links para download. Args: dataset_id: Nome (slug) ou UUID do dataset (ex: "hospitais-leitos"). Returns: Detalhes completos do dataset com lista de recursos.
  - Parâmetros: `dataset_id` (string; obrigatório).
- **`opendatasus_listar_datasets_conhecidos`** — Lista os datasets mais importantes do OpenDataSUS. Retorna uma lista curada dos principais datasets disponíveis: hospitais/leitos, vacinação, SRAG, SISAGUA (água) e SINAN (agravos). Returns: Lista dos datasets mais relevantes com descrição.
  - Parâmetros: nenhum.

### `opensky` — 6 tools

- **`opensky_chegadas_aeroporto`** — Chegadas em um aeroporto nas últimas N horas. Args: icao_aeroporto: Código ICAO. horas: Janela (padrão 6, máximo 168). Returns: Tabela callsign x origem x horários.
  - Parâmetros: `horas` (integer; opcional); padrão 6; `icao_aeroporto` (string; obrigatório).
- **`opensky_info_opensky`** — Metadados do feature OpenSky (bbox, rate limits, cobertura).
  - Parâmetros: nenhum.
- **`opensky_partidas_aeroporto`** — Partidas de um aeroporto nas últimas N horas. Args: icao_aeroporto: Código ICAO (ex: SBGR, SBKP, SBGL, SBBR). horas: Janela no passado (padrão 6, máximo 168). Returns: Tabela callsign x destino x horários.
  - Parâmetros: `horas` (integer; opcional); padrão 6; `icao_aeroporto` (string; obrigatório).
- **`opensky_rastrear_aeronave`** — Trajetória live de uma aeronave. Args: icao24: Endereço ICAO 24-bit (6 chars hex). Returns: Tabela com pontos da trajetória.
  - Parâmetros: `icao24` (string; obrigatório).
- **`opensky_voos_aeronave`** — Histórico de voos de uma aeronave nos últimos N dias. Args: icao24: Endereço ICAO 24-bit (6 chars hex). dias: Janela (padrão 7, máximo 30). Returns: Tabela com origem/destino/horários.
  - Parâmetros: `dias` (integer; opcional); padrão 7; `icao24` (string; obrigatório).
- **`opensky_voos_ao_vivo_brasil`** — Aeronaves ativas sobre o Brasil agora (ADS-B live). Args: limite: Máx linhas (padrão 50, máximo 200). Returns: Tabela callsign x país x posição x altitude x velocidade.
  - Parâmetros: `limite` (integer; opcional); padrão 50.

### `pix` — 3 tools

- **`pix_contestacoes_fraudes_med`** — Consulta contestações e indicadores mensais do MED publicados pelo BCB. Inclui quantidades contestadas, aceitas/rejeitadas, devoluções integrais e parciais e valor residual não devolvido. A fonte trata de suspeitas e casos no MED, não de uma lista de fraudes confirmadas. Informe ano e mes juntos para um período; sem data, consulta o mês mais recente disponível. top é limitado a 60 registros, mas o BCB pode publicar menos.
  - Parâmetros: `ano` (object; opcional); padrão None; `mes` (object; opcional); padrão None; `top` (integer; opcional); padrão 12.
- **`pix_estatisticas_nacionais`** — Consulta estatísticas nacionais agregadas do Pix por perfil e finalidade. pagador/recebedor aceitam PF ou PJ. Os outros filtros correspondem às dimensões publicadas pelo BCB. Valores agregados, sem dados individuais. Informe ano e mes juntos para um período específico; omitindo ambos, consulta o mês mais recente disponível. top é limitado a 100 registros.
  - Parâmetros: `ano` (object; opcional); padrão None; `faixa_etaria_pagador` (object; opcional); padrão None; `faixa_etaria_recebedor` (object; opcional); padrão None; `finalidade` (object; opcional); padrão None; `forma_iniciacao` (object; opcional); padrão None; `mes` (object; opcional); padrão None; `natureza` (object; opcional); padrão None; `pagador` (object; opcional); padrão None; `recebedor` (object; opcional); padrão None; `regiao_pagador` (object; opcional); padrão None; `regiao_recebedor` (object; opcional); padrão None; `top` (integer; opcional); padrão 20.
- **`pix_transacoes_por_municipio`** — Consulta totais mensais do Pix por município, estado ou região. Inclui valores e quantidades pagas/recebidas por PF e PJ e contagem agregada de pessoas; não contém transações individuais nem identifica usuários. Município aceita nome parcial ou código IBGE; estado aceita UF, código IBGE ou nome; região aceita sigla ou nome. Informe ano e mes juntos para um período específico; omitindo ambos, consulta o mês mais recente disponível. top é limitado a 100 registros.
  - Parâmetros: `ano` (object; opcional); padrão None; `estado` (object; opcional); padrão None; `mes` (object; opcional); padrão None; `municipio` (object; opcional); padrão None; `regiao` (object; opcional); padrão None; `top` (integer; opcional); padrão 20.

### `planejar` — 1 tools

- **`planejar_consulta`** — Cria um plano de execução para consultas complexas. Analisa a pergunta, identifica quais tools usar, em que ordem, e quais etapas dependem de outras. Útil para consultas que precisam de múltiplas chamadas combinadas. Args: query: Pergunta em linguagem natural (ex: "compare os gastos do deputado X com a média").
  - Parâmetros: `query` (string; obrigatório).

### `recomendar` — 1 tools

- **`recomendar_tools`** — Recomenda tools relevantes a partir de uma pergunta em linguagem natural. Usa IA para entender sua intenção e sugerir as tools mais adequadas do mcp-brasil, explicando quando e como usar cada uma. Args: query: Pergunta ou descrição do que você precisa (ex: "quero dados sobre gastos do governo federal").
  - Parâmetros: `query` (string; obrigatório).

### `redator` — 5 tools

- **`redator_consultar_pronome_tratamento`** — Retorna o pronome de tratamento correto para um cargo público. Segue a tabela oficial do Manual de Redação da Presidência (3ª edição). REGRAS IMPORTANTES: - "Excelentíssimo" é reservado APENAS para os 3 Chefes de Poder (Presidente da República, do Congresso Nacional e do STF) - Demais autoridades: vocativo "Senhor/Senhora + Cargo" - Digníssimo (DD) e Ilustríssimo (Ilmo.) foram ABOLIDOS - Evitar "Doutor" indiscriminadamente Args: cargo: Cargo do destinatário (ex: "Governador", "Secretário", "Juiz"). Returns: Pronome de tratamento, vocativo, abreviatura e endereçamento.
  - Parâmetros: `cargo` (string; obrigatório).
- **`redator_formatar_data_extenso`** — Formata a data atual no padrão oficial brasileiro por extenso. Segue o Manual de Redação: nome da cidade (sem sigla da UF na data), dia ordinal se for 1º, cardinal sem zero à esquerda para os demais, mês com inicial minúscula, ponto-final ao término. Args: cidade: Nome da cidade. Default: Brasília. estado: Sigla do estado (UF). Default: DF. Returns: Data formatada (ex: "Brasília, 22 de março de 2026.").
  - Parâmetros: `cidade` (string; opcional); padrão Brasília; `estado` (string; opcional); padrão DF.
- **`redator_gerar_numeracao`** — Gera a numeração oficial de um documento. Segue o padrão do Manual de Redação: TIPO Nº NÚMERO/ANO/SIGLAS. Siglas do setor vão da menor para a maior hierarquia. Nota: Na 3ª edição do Manual, "memorando" e "aviso" foram abolidos. Ambos são automaticamente convertidos para "OFÍCIO". Args: tipo: Tipo do documento (oficio, despacho, portaria, parecer, nota_tecnica, ata). Aceita "memorando" por retrocompatibilidade. numero: Número sequencial do documento. ano: Ano do documento (default: ano atual). setor: Siglas do setor (ex: SAA/SE/MT). Opcional. Returns: Numeração formatada (ex: "OFÍCIO Nº 652/2026/SAA/SE/MT").
  - Parâmetros: `ano` (object; opcional); padrão None; `numero` (integer; obrigatório); `setor` (string; opcional); padrão ; `tipo` (string; obrigatório).
- **`redator_listar_tipos_documento`** — Lista todos os tipos de documento oficial suportados. Na 3ª edição do Manual de Redação, "memorando" e "aviso" foram abolidos como tipos distintos — tudo é "ofício" agora. Returns: Lista formatada dos tipos com descrição.
  - Parâmetros: nenhum.
- **`redator_validar_documento`** — Valida se um documento segue as normas de redação oficial. Verifica aspectos formais conforme o Manual de Redação (3ª edição): data por extenso, fecho adequado, numeração, gerúndios, parágrafos. Args: texto: Texto do documento para validar. tipo: Tipo do documento (oficio, despacho, portaria, parecer, nota_tecnica, ata). Returns: Relatório de validação com problemas encontrados e sugestões.
  - Parâmetros: `texto` (string; obrigatório); `tipo` (string; obrigatório).

### `rename` — 5 tools

- **`rename_buscar_medicamento_rename`** — Busca medicamentos na RENAME (Relação Nacional de Medicamentos Essenciais) do SUS. Pesquisa por nome comercial ou princípio ativo. A RENAME lista os medicamentos que devem estar disponíveis em todas as unidades do SUS. Args: nome: Nome do medicamento ou princípio ativo (ex: "paracetamol", "insulina"). Returns: Tabela com medicamentos encontrados na RENAME.
  - Parâmetros: `nome` (string; obrigatório).
- **`rename_estatisticas_rename`** — Retorna estatísticas consolidadas da RENAME. Mostra o total de medicamentos, grupos terapêuticos, distribuição por via de administração e disponibilidade em UBS. Returns: Resumo estatístico da RENAME.
  - Parâmetros: nenhum.
- **`rename_listar_grupos_terapeuticos`** — Lista todos os grupos terapêuticos da RENAME. Retorna a lista completa de categorias de medicamentos na Relação Nacional de Medicamentos Essenciais. Returns: Lista numerada de grupos terapêuticos.
  - Parâmetros: nenhum.
- **`rename_listar_por_grupo_terapeutico`** — Lista medicamentos da RENAME por grupo terapêutico. Exemplos de grupos: "antibióticos", "anti-hipertensivos", "antidiabéticos", "antidepressivos", "analgésicos", "antiparasitários". Args: grupo: Nome do grupo terapêutico (busca parcial, ex: "antibió"). Returns: Tabela com medicamentos do grupo informado.
  - Parâmetros: `grupo` (string; obrigatório).
- **`rename_verificar_disponibilidade_sus`** — Verifica se um medicamento está na RENAME e disponível no SUS. Útil para saber se um medicamento deve ser fornecido gratuitamente nas Unidades Básicas de Saúde (UBS) ou apenas em unidades especializadas. Args: nome: Nome do medicamento ou princípio ativo (ex: "losartana"). Returns: Status de disponibilidade do medicamento no SUS.
  - Parâmetros: `nome` (string; obrigatório).

### `saude` — 15 tools

- **`saude_buscar_alertas_dengue`** — Busca alertas epidemiológicos de dengue, chikungunya ou zika (InfoDengue). Consulta a API do InfoDengue (Fiocruz/FGV) para obter alertas semanais de arboviroses em um município. Retorna nível de alerta, casos estimados, incidência por 100 mil habitantes e número reprodutivo (Rt). Args: municipio: Nome do município (ex: "Rio de Janeiro", "Fortaleza"). doenca: Doença a consultar: "dengue", "chikungunya" ou "zika" (padrão: "dengue"). semana_inicio: Semana epidemiológica inicial (1-52, padrão: 1). semana_fim: Semana epidemiológica final (1-52, padrão: 52). ano_inicio: Ano epidemiológico inicial (ex: 2024). Se omitido, usa o ano atual. ano_fim: Ano epidemiológico final. Se omitido, usa o ano atual. Returns: Tabela com alertas semanais de arbovirose.
  - Parâmetros: `ano_fim` (object; opcional); padrão None; `ano_inicio` (object; opcional); padrão None; `doenca` (string; opcional); padrão dengue; `municipio` (string; obrigatório); `semana_fim` (integer; opcional); padrão 52; `semana_inicio` (integer; opcional); padrão 1.
- **`saude_buscar_estabelecimento_por_cnes`** — Consulta os dados completos de um estabelecimento pelo código CNES. Retorna detalhes como endereço, telefone, CNPJ, coordenadas geográficas, tipo de gestão e data de atualização. Útil para obter informações de contato e localização precisa de um estabelecimento específico. Args: cnes: Código CNES do estabelecimento (7 dígitos, ex: "1234567"). Returns: Ficha detalhada do estabelecimento.
  - Parâmetros: `cnes` (string; obrigatório).
- **`saude_buscar_estabelecimentos`** — Busca estabelecimentos de saúde cadastrados no CNES/DataSUS. Consulta o Cadastro Nacional de Estabelecimentos de Saúde para encontrar hospitais, UBS, clínicas e outros estabelecimentos. Filtre por município ou UF para resultados mais relevantes. Args: codigo_municipio: Código IBGE do município (ex: "355030" para São Paulo). codigo_uf: Código IBGE do estado (ex: "35" para SP, "33" para RJ). status: 1 para ativos, 0 para inativos. Se omitido, retorna todos. limit: Número máximo de resultados (padrão: 20, máximo: 100). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com estabelecimentos encontrados.
  - Parâmetros: `codigo_municipio` (object; opcional); padrão None; `codigo_uf` (object; opcional); padrão None; `limit` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0; `status` (object; opcional); padrão None.
- **`saude_buscar_municipio_geocodigo`** — Busca o geocódigo IBGE de um município pelo nome. Pesquisa no cadastro de 5.570 municípios brasileiros (IBGE) de forma insensível a acentos. Útil para obter o geocódigo necessário em consultas ao InfoDengue e outros sistemas. Args: nome: Nome ou parte do nome do município (ex: "São Paulo", "campinas"). uf: Sigla da UF para filtrar (ex: "SP", "RJ"). Se omitido, busca em todos. Returns: Tabela com municípios encontrados e seus geocódigos.
  - Parâmetros: `nome` (string; obrigatório); `uf` (object; opcional); padrão None.
- **`saude_buscar_por_coordenadas`** — Busca estabelecimentos próximos a uma coordenada geográfica. Busca estabelecimentos no município e ordena pela distância estimada em relação ao ponto informado. Requer código IBGE do município pois a API CNES não suporta busca direta por coordenadas. Args: latitude: Latitude do ponto de referência (ex: -5.0892). longitude: Longitude do ponto de referência (ex: -42.8019). codigo_municipio: Código IBGE do município (ex: "220040" para Teresina). limit: Número máximo de resultados (padrão: 20, máximo: 100). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com estabelecimentos ordenados por distância estimada.
  - Parâmetros: `codigo_municipio` (string; obrigatório); `latitude` (number; obrigatório); `limit` (integer; opcional); padrão 20; `longitude` (number; obrigatório); `offset` (integer; opcional); padrão 0.
- **`saude_buscar_por_tipo`** — Busca estabelecimentos de saúde por tipo específico. Use listar_tipos_estabelecimento() para ver os códigos disponíveis. Exemplos: "05" Hospital Geral, "02" Centro de Saúde/UBS, "73" Pronto Atendimento, "70" Centro de Atenção Psicossocial (CAPS). Args: codigo_tipo: Código do tipo de estabelecimento (ex: "05" para Hospital Geral). codigo_municipio: Código IBGE do município (ex: "355030" para São Paulo). codigo_uf: Código IBGE do estado (ex: "35" para SP). limit: Número máximo de resultados (padrão: 20, máximo: 100). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com estabelecimentos do tipo informado.
  - Parâmetros: `codigo_municipio` (object; opcional); padrão None; `codigo_tipo` (string; obrigatório); `codigo_uf` (object; opcional); padrão None; `limit` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0.
- **`saude_buscar_profissionais`** — Busca profissionais de saúde cadastrados no CNES/DataSUS. **Nota:** O endpoint /cnes/profissionais foi descontinuado pela API do DataSUS. Esta tool retorna uma mensagem informativa. Args: codigo_municipio: Código IBGE do município (ex: "355030"). cnes: Código CNES do estabelecimento (ex: "1234567"). limit: Número máximo de resultados (padrão: 20, máximo: 100). offset: Deslocamento para paginação (padrão: 0). Returns: Mensagem informando que o endpoint foi descontinuado.
  - Parâmetros: `cnes` (object; opcional); padrão None; `codigo_municipio` (object; opcional); padrão None; `limit` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0.
- **`saude_buscar_situacao_gripe`** — Busca a situação atual de síndrome respiratória aguda grave (SRAG/gripe). Consulta dados do InfoGripe (Fiocruz) com alertas semanais por UF sobre a situação de síndromes gripais, incluindo nível de alerta, casos estimados e tendência. Fonte: boletim semanal InfoGripe. Returns: Tabela com situação por UF.
  - Parâmetros: nenhum.
- **`saude_buscar_urgencias`** — Busca UPAs, Pronto-Socorros e unidades de urgência/emergência ativas. Ideal para encontrar rapidamente onde buscar atendimento de urgência em um município ou estado. Retorna nome, tipo, endereço e código CNES. Args: codigo_municipio: Código IBGE do município (ex: "220040" para Teresina). codigo_uf: Código IBGE do estado (ex: "22" para PI). limit: Número máximo de resultados (padrão: 20, máximo: 100). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com unidades de urgência/emergência encontradas.
  - Parâmetros: `codigo_municipio` (object; opcional); padrão None; `codigo_uf` (object; opcional); padrão None; `limit` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0.
- **`saude_comparar_municipios`** — Compara a infraestrutura de saúde entre 2 a 5 municípios. Para cada município, busca total de estabelecimentos, leitos existentes, leitos SUS e profissionais, apresentando uma tabela comparativa. Args: codigos_municipios: Lista de 2 a 5 códigos IBGE de municípios (ex: ["355030", "330455"] para São Paulo e Rio). Returns: Tabela comparativa entre os municípios.
  - Parâmetros: `codigos_municipios` (array; obrigatório).
- **`saude_consultar_leitos`** — Consulta hospitais e leitos cadastrados no DataSUS. Retorna dados sobre leitos existentes e leitos SUS por hospital, incluindo tipo de unidade e natureza jurídica. Útil para análise de capacidade hospitalar. Args: limit: Número máximo de resultados (padrão: 20, máximo: 1000). offset: Deslocamento para paginação (padrão: 0). Returns: Tabela com hospitais e leitos encontrados.
  - Parâmetros: `limit` (integer; opcional); padrão 20; `offset` (integer; opcional); padrão 0.
- **`saude_listar_bases_datasus`** — Lista as principais bases de dados do DATASUS. Retorna um catálogo das 9 bases de dados mais relevantes do DATASUS, incluindo sigla, nome, descrição, cobertura temporal e dimensões disponíveis. Útil para entender quais dados de saúde existem no Brasil. Returns: Tabela com as bases de dados do DATASUS.
  - Parâmetros: nenhum.
- **`saude_listar_doencas_notificaveis`** — Lista doenças de notificação compulsória registradas no SINAN. Retorna as doenças e agravos que devem ser notificados ao Sistema de Informação de Agravos de Notificação (SINAN). Filtre por categoria para focar em tipos específicos (ex: "Arbovirose", "Respiratória"). Args: categoria: Filtrar por categoria (ex: "Arbovirose", "Respiratória", "Zoonose", "Ocupacional", "Infecciosa", "Parasitária", "Alimentar", "Externa"). Se omitido, retorna todas. Returns: Tabela com doenças notificáveis.
  - Parâmetros: `categoria` (object; opcional); padrão None.
- **`saude_listar_tipos_estabelecimento`** — Lista todos os tipos de estabelecimento de saúde do CNES. Retorna a tabela de tipos (código e descrição) usados na classificação dos estabelecimentos de saúde do SUS, como hospitais, UBS, CAPS, etc. Returns: Tabela com todos os tipos de estabelecimento.
  - Parâmetros: nenhum.
- **`saude_resumo_rede_municipal`** — Gera um resumo da rede de saúde de um município. Consolida dados de estabelecimentos, leitos e profissionais para apresentar uma visão geral da infraestrutura de saúde. Útil para análises de cobertura e comparações entre municípios. Args: codigo_municipio: Código IBGE do município (ex: "355030" para São Paulo). Returns: Resumo consolidado com totais por tipo, leitos e profissionais.
  - Parâmetros: `codigo_municipio` (string; obrigatório).

### `senado` — 29 tools (inclui 1 extensão local)

- **`senado_agenda_comissoes`** — Consulta a agenda de comissões do Senado para uma data. Args: data: Data no formato AAAAMMDD (ex: 20240315). Returns: Tabela com reuniões de comissões na data.
  - Parâmetros: `data` (string; obrigatório).
- **`senado_agenda_plenario`** — Consulta a agenda do plenário do Senado para um mês. Args: ano: Ano (ex: 2024). mes: Mês (01-12). Returns: Tabela com sessões plenárias do mês.
  - Parâmetros: `ano` (string; obrigatório); `mes` (string; obrigatório).
- **`senado_buscar_materia`** — Busca processos legislativos no endpoint atual `/processo` do Senado (substitui a rota de matérias descontinuada). Filtra por tipo, número, ano, palavra-chave e tramitação; retorna até cinco resultados compactos com identificação, ementa/apelido, situação, autoria e link oficial. Matéria/projeto não é prova de vigência legal.
  - Parâmetros: `ano` (object; opcional); padrão None; `keywords` (object; opcional); padrão None; `numero` (object; opcional); padrão None; `sigla_tipo` (object; opcional); padrão None; `tramitando` (boolean; opcional); padrão False.
- **`senado_buscar_senador`** — Busca detalhes de um senador pelo código. Retorna perfil completo com nome, partido, UF, contato e mandato. Args: codigo: Código do senador na API do Senado. Returns: Perfil detalhado do senador.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_buscar_senador_por_nome`** — Busca senadores em exercício pelo nome. Pesquisa parcial no nome dos senadores da legislatura atual. Args: nome: Nome ou parte do nome do senador. Returns: Tabela com senadores encontrados.
  - Parâmetros: `nome` (string; obrigatório).
- **`senado_consultar_materia`** — Busca no endpoint atual de processos do Senado por identificador como `PL 1000/2024` ou assunto. Retorna até cinco resultados compactos com situação, autoria e links oficiais. Identifique projeto como projeto, não como lei vigente.
  - Parâmetros: `consulta` (string; obrigatório).
- **`senado_consultar_tramitacao_materia`** — Consulta a tramitação de uma matéria legislativa no Senado. Mostra o histórico de tramitação com datas, locais e situações. Args: codigo: Código da matéria na API do Senado. Returns: Lista de eventos de tramitação.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_detalhe_comissao`** — Obtém detalhes de uma comissão do Senado. Args: codigo: Código da comissão na API do Senado. Returns: Detalhes da comissão.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_detalhe_materia`** — Obtém detalhes do processo atual pelo ID do processo (vindo do link de busca) ou por sigla/número/ano, como `PL 2338/2023`. Retorna ementa, situação, tramitação e links oficiais do processo/documento.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_detalhe_votacao`** — Obtém detalhes de uma votação do Senado, incluindo placar. Args: codigo_sessao: Código da sessão de votação. Returns: Detalhes da votação com placar.
  - Parâmetros: `codigo_sessao` (string; obrigatório).
- **`senado_despesas_senador`** — Consulta gastos agrupados de um senador na API administrativa oficial do Senado: CEAPS, gastos fora da cota, benefícios e pessoal. Omitir ano consulta o exercício mais recente. Args: codigo (ID vindo de `senado_listar_senadores`), ano (opcional).
  - Parâmetros: `ano` (integer; opcional); `codigo` (integer; obrigatório).
- **`senado_emendas_materia`** — Lista emendas apresentadas a uma matéria legislativa do Senado. Retorna emendas com autor, tipo, decisão e link para o documento. Args: codigo: Código da matéria na API do Senado. Returns: Tabela com emendas da matéria.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_legislatura_atual`** — Consulta informações da legislatura atual do Senado. Returns: Dados da legislatura (número, período).
  - Parâmetros: nenhum.
- **`senado_listar_blocos`** — Lista blocos parlamentares (coalizões) do Senado Federal. Retorna os blocos ativos com partidos integrantes. Returns: Tabela com blocos parlamentares.
  - Parâmetros: nenhum.
- **`senado_listar_comissoes`** — Lista comissões do Senado Federal. Inclui comissões permanentes, temporárias, CPIs e subcomissões. Returns: Tabela com comissões do Senado.
  - Parâmetros: nenhum.
- **`senado_listar_liderancas`** — Lista lideranças do Senado Federal. Retorna líderes de partidos, blocos e governo com seus cargos. Returns: Tabela com lideranças do Senado.
  - Parâmetros: nenhum.
- **`senado_listar_senadores`** — Lista todos os senadores em exercício no Senado Federal. Retorna a lista completa de senadores da legislatura atual com partido e UF. Returns: Tabela com senadores em exercício.
  - Parâmetros: nenhum.
- **`senado_listar_votacoes`** — Lista votações do plenário do Senado em um ano. Args: ano: Ano das votações (ex: 2024). Returns: Tabela com votações do ano.
  - Parâmetros: `ano` (string; obrigatório).
- **`senado_membros_comissao`** — Lista membros de uma comissão do Senado. Args: codigo: Código da comissão na API do Senado. Returns: Tabela com membros da comissão.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_partidos_senado`** — Lista partidos com representação no Senado Federal. Retorna os partidos ordenados pelo número de senadores em exercício. Returns: Tabela com partidos e quantidade de senadores.
  - Parâmetros: nenhum.
- **`senado_perfil_senador_completo`** — Retorna perfil público, contato, dados de mandato e página oficial do senador.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_relatorias_senador`** — Consulta matérias de relatoria de um senador. Retorna as matérias para as quais o senador foi designado relator. Args: codigo: Código do senador na API do Senado. Returns: Tabela com relatorias do senador.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_reunioes_comissao`** — Lista reuniões de uma comissão do Senado. Args: codigo: Código da comissão na API do Senado. Returns: Tabela com reuniões da comissão.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_textos_materia`** — Lista textos e documentos de uma matéria legislativa. Retorna links para os documentos oficiais (texto original, emendas, pareceres, etc.). Args: codigo: Código da matéria na API do Senado. Returns: Lista de documentos com URLs.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_tipos_materia`** — Lista os tipos de matéria legislativa do Senado. Retorna as siglas e descrições dos principais tipos de proposição. Returns: Tabela com tipos de matéria.
  - Parâmetros: nenhum.
- **`senado_ufs_senado`** — Lista unidades federativas com representação no Senado Federal. Retorna os estados ordenados pela sigla com o número de senadores em exercício. Returns: Tabela com UFs e quantidade de senadores.
  - Parâmetros: nenhum.
- **`senado_votacoes_recentes`** — Lista votações do Senado em uma data específica. Args: data: Data no formato AAAAMMDD (ex: 20240315). Returns: Tabela com votações da data.
  - Parâmetros: `data` (string; obrigatório).
- **`senado_votacoes_senador`** — Consulta votações em que um senador participou, incluindo data da sessão e o voto individual quando publicado. Args: codigo: Código do senador na API do Senado. Returns: Lista de votações.
  - Parâmetros: `codigo` (string; obrigatório).
- **`senado_votos_materia`** — Consulta votações de uma matéria legislativa no Senado. Mostra resultados com placar (Sim/Não/Abstenção). Args: codigo: Código da matéria na API do Senado. Returns: Lista de votações com resultados.
  - Parâmetros: `codigo` (string; obrigatório).

### `siconfi` — 7 tools

- **`siconfi_anexos_populares`** — Lista os anexos RREO e RGF mais consultados (referência rápida, offline).
  - Parâmetros: nenhum.
- **`siconfi_consultar_dca`** — Consulta DCA (Declaração de Contas Anuais) de um ente. DCA é a prestação anual detalhada — receitas, despesas por função, ativos, passivos, patrimônio. Args: exercicio: Ano de referência. ente_id: Código IBGE do ente. anexo: Anexo específico (ex: "DCA-Anexo I-AB" para balanço orçamentário).
  - Parâmetros: `anexo` (object; opcional); padrão None; `ente_id` (integer; obrigatório); `exercicio` (integer; obrigatório).
- **`siconfi_consultar_rgf`** — Consulta RGF (Relatório de Gestão Fiscal — LRF) de um ente. RGF verifica limites da LRF: despesa de pessoal, dívida consolidada, garantias e operações de crédito. Args: exercicio: Ano do relatório. periodo: Quadrimestre (1-3) ou semestre (1-2). ente_id: Código IBGE do ente. poder: E=Executivo (padrão), L=Legislativo, J=Judiciário, M=MP, D=Defensoria. periodicidade: Q=quadrimestral (padrão), S=semestral. anexo: Anexo específico (ex: "RGF-Anexo 01" para despesa com pessoal). simplificado: Se True, usa "RGF Simplificado". esfera: Filtra por esfera.
  - Parâmetros: `anexo` (object; opcional); padrão None; `ente_id` (integer; obrigatório); `esfera` (object; opcional); padrão None; `exercicio` (integer; obrigatório); `periodicidade` (string; opcional); padrão Q; `periodo` (integer; obrigatório); `poder` (string; opcional); padrão E; `simplificado` (boolean; opcional); padrão False.
- **`siconfi_consultar_rreo`** — Consulta RREO (Relatório Resumido da Execução Orçamentária) de um ente. RREO é publicado bimestralmente (6 períodos/ano) e consolida receitas e despesas. Use para análises de execução orçamentária municipal/estadual. Args: exercicio: Ano do relatório (ex: 2024). periodo: Bimestre (1-6). Ex: 1=Jan-Fev, 6=Nov-Dez. ente_id: Código IBGE do ente (obter via listar_entes). anexo: Anexo específico (ex: "RREO-Anexo 03"). Omita para retornar todos. simplificado: Se True, usa "RREO Simplificado" (prefeituras < 50k hab). esfera: Filtra por esfera (U/E/M/D).
  - Parâmetros: `anexo` (object; opcional); padrão None; `ente_id` (integer; obrigatório); `esfera` (object; opcional); padrão None; `exercicio` (integer; obrigatório); `periodo` (integer; obrigatório); `simplificado` (boolean; opcional); padrão False.
- **`siconfi_extrato_entregas`** — Lista situação das entregas declaratórias (RREO, RGF, DCA) de um ente no ano. Útil para checar quais relatórios já foram declarados antes de consultá-los. Args: ente_id: Código IBGE do ente. ano: Exercício de referência.
  - Parâmetros: `ano` (integer; obrigatório); `ente_id` (integer; obrigatório).
- **`siconfi_listar_anexos_relatorios`** — Catálogo de anexos disponíveis (RREO/RGF/DCA) por esfera — referência.
  - Parâmetros: nenhum.
- **`siconfi_listar_entes`** — Lista entes federados declarantes do SICONFI (União, estados, DF, municípios). Retorna nome, código IBGE, UF, esfera e população. Use esse cód. IBGE como ``id_ente`` nas demais tools (consultar_rreo, consultar_rgf, consultar_dca). Args: uf: Filtra por UF (ex: "SP"). Opcional. tipo: Filtra por esfera — "U" União, "E" Estado, "M" Município, "D" DF.
  - Parâmetros: `tipo` (object; opcional); padrão None; `uf` (object; opcional); padrão None.

### `sinesp` — 6 tools

As consultas `dpf`/`dprf` usam as páginas oficiais atuais da PF e da PRF quando o CKAN legado do MJSP não responde. Isso fornece catálogo e links de arquivos oficiais, não análise direta dos registros. Para acidentes e multas da PRF, a página oficial publica CSVs por ano; para ePol/SINARM e outros dados da PF, confira recursos e data de atualização no catálogo Dados.gov.br. Cadastros antigos de postos e delegacias do MJSP não devem ser apresentados como dados atuais. Respostas devem ser compactas e trazer link da fonte; não expor erros internos ou JSON bruto ao usuário.

- **`sinesp_buscar_datasets_mjsp`** — Busca no catálogo MJSP. Para PF/PRF, consulta também as páginas oficiais atuais e retorna arquivos e fontes; para os demais temas depende do CKAN. Não é consulta analítica dos dados. Args: `texto` (ex.: “PRF acidentes 2026”, “PF ePol”); `limite`: até 50 resultados. Resposta Telegram: título, órgão, link e metadados úteis; sem JSON bruto.
  - Parâmetros: `limite` (integer; opcional); padrão 10; `texto` (string; obrigatório).
- **`sinesp_detalhar_dataset_mjsp`** — Exibe detalhes completos de um dataset do MJSP incluindo arquivos. Retorna metadados, descrição e lista de recursos (arquivos CSV, XLSX, PDF) com URLs de download direto. Args: dataset_id: Slug do dataset (ex: "sistema-nacional-de-estatisticas-de-seguranca-publica"). Returns: Detalhes do dataset com lista de arquivos para download.
  - Parâmetros: `dataset_id` (string; obrigatório).
- **`sinesp_listar_datasets_grupo_seguranca`** — Lista datasets do grupo de segurança pública no portal MJSP. Filtra por grupo temático. O padrão é "seguranca-publica" mas também aceita "combate-as-drogas", "justica-e-legislacao", etc. Args: grupo: Slug do grupo temático (padrão: "seguranca-publica"). Returns: Datasets do grupo temático.
  - Parâmetros: `grupo` (string; opcional); padrão seguranca-publica.
- **`sinesp_listar_datasets_mjsp`** — Lista o catálogo MJSP se o CKAN responder; se indisponível, informa a falha e oferece páginas oficiais PF/PRF sem alegar lista completa ou contagens.
  - Parâmetros: nenhum.
- **`sinesp_listar_datasets_organizacao`** — Para `dpf`/`pf` e `dprf`/`prf`, lista os itens publicados nas páginas oficiais atuais; para outras organizações, consulta CKAN se disponível. Itens são links/catálogos, não resultados estatísticos processados.
  - Parâmetros: `org_id` (string; obrigatório).
- **`sinesp_listar_organizacoes_mjsp`** — Lista organizações e contagens quando CKAN responde; em indisponibilidade, aponta PF/PRF sem inventar contagens. Para consulta Dados.gov.br, distinguir organização publicadora e título do conjunto.
  - Parâmetros: nenhum.

### `spu` — 8 tools

- **`spu_geo_buscar_imoveis_area_spu`** — Lista imóveis cadastrados da União dentro de uma área (bbox). Consulta a camada `vw_imv_localizacao_imovel_p` (pontos geocodificados de imóveis da SPU) dentro do retângulo fornecido. Args: bbox: "minLon,minLat,maxLon,maxLat" em EPSG:4326 (decimal degrees). Exemplo: "-43.3,-23.0,-43.1,-22.8" (zona portuária do Rio). limite: Máximo de imóveis a retornar (padrão 20, máximo razoável ~100). Returns: Tabela com RIP, tipo, endereço e coordenadas dos imóveis encontrados.
  - Parâmetros: `bbox` (string; obrigatório); `limite` (integer; opcional); padrão 20.
- **`spu_geo_consultar_ponto_spu`** — Verifica se um ponto (lat, lon) cai em terras da União. Consulta as principais camadas territoriais da SPU (terrenos de marinha, acrescidos, marginais, ilhas federais, praias, manguezais) e reporta em quais o ponto está contido. Args: lat: Latitude em graus decimais (EPSG:4326). lon: Longitude em graus decimais (EPSG:4326). Returns: Resumo com as camadas atingidas e propriedades dos trechos.
  - Parâmetros: `lat` (number; obrigatório); `lon` (number; obrigatório).
- **`spu_geo_detalhar_camada_spu`** — Retorna metadados detalhados de uma camada do GeoPortal SPU. Args: camada_id: Identificador curto (ex: 'terreno_marinha', 'imovel_localizacao'). Returns: Metadados da camada (typename, geometria, descrição).
  - Parâmetros: `camada_id` (string; obrigatório).
- **`spu_geo_listar_camadas_spu`** — Lista as camadas geoespaciais disponíveis no GeoPortal SPU. Retorna o catálogo curado de camadas com identificador curto, nome completo no GeoServer, tipo de geometria e descrição. Use o campo `id` nas demais tools para referenciar a camada. Returns: Tabela com as camadas disponíveis.
  - Parâmetros: nenhum.
- **`spu_imoveis_buscar_imoveis_spu`** — Lista imóveis da União filtrados por órgão, UF, município, regime ou tipo. Todos os parâmetros são opcionais e combináveis (AND lógico). Pelo menos um filtro é **altamente recomendado** — sem filtros, retorna apenas os primeiros `limite` registros. Args: orgao_sigla: Sigla do órgão ou órgão superior (ex: "MEC", "MD", "MGI"). Compara case-insensitive contra `orgao_superior_sigla` e `orgao_sigla`. uf: Sigla da UF (ex: "DF", "SP", "RJ"). municipio: Substring do nome do município (ex: "Rio de Janeiro", "brasília"). regime: Substring do regime de utilização (ex: "aforamento", "imóvel funcional", "cessão", "uso em serviço público"). tipo_destinacao: Substring do tipo (ex: "apartamento", "terreno", "fazenda"). limite: Máximo de imóveis a retornar (padrão 30, máximo 200). Returns: Tabela com órgão, UF, município, regime, tipo, endereço e valor.
  - Parâmetros: `limite` (integer; opcional); padrão 30; `municipio` (object; opcional); padrão None; `orgao_sigla` (object; opcional); padrão None; `regime` (object; opcional); padrão None; `tipo_destinacao` (object; opcional); padrão None; `uf` (object; opcional); padrão None.
- **`spu_imoveis_info_dataset_spu`** — Metadados do dataset de patrimônio da União (Raio-X APF). Retorna total de imóveis, mês(es) de referência e URLs originais do dataset republicado pelo MGI em repositorio.dados.gov.br. Returns: Resumo com metadados do dataset e estado do cache.
  - Parâmetros: nenhum.
- **`spu_imoveis_resumo_orgaos_spu`** — Agrega o patrimônio da União por órgão superior. Args: top: Quantidade de órgãos a exibir no ranking (padrão 15). Returns: Tabela ordenada pelo número de imóveis (desc) com contagem, área total, área construída e valor total por órgão superior.
  - Parâmetros: `top` (integer; opcional); padrão 15.
- **`spu_imoveis_resumo_ufs_spu`** — Agrega o patrimônio da União por UF. Returns: Tabela com contagem de imóveis, área total, valor total e valor total de aluguel por UF (ordenado desc por quantidade).
  - Parâmetros: nenhum.

### `tabua` — 7 tools

- **`tabua_mares_buscar_portos`** — Busca informações detalhadas de portos específicos pelo ID. Retorna dados como localização geográfica, fuso horário e nível médio do mar. Args: ids: Lista de IDs de portos (ex: ['pb01', 'al01', 'rj02']). Returns: Detalhes de cada porto encontrado.
  - Parâmetros: `ids` (array; obrigatório).
- **`tabua_mares_consultar_tabua_mare`** — Consulta a tábua de marés de um porto para dias específicos de um mês. Retorna os horários e níveis de maré alta e baixa para cada dia solicitado. Use listar_portos primeiro para descobrir o ID do porto desejado. Args: porto_id: ID do porto (ex: 'pb01', 'al01'). mes: Mês desejado (1-12). dias: Dias no formato '1,2,3' ou '1,5-13' (dias específicos e/ou intervalos). Returns: Tábua de marés formatada com horários e níveis.
  - Parâmetros: `dias` (string; obrigatório); `mes` (integer; obrigatório); `porto_id` (string; obrigatório).
- **`tabua_mares_listar_estados_costeiros`** — Lista os 17 estados costeiros do Brasil com portos disponíveis para consulta de marés. Use esta tool para descobrir quais estados têm dados de maré disponíveis. Returns: Tabela com sigla e nome de cada estado costeiro.
  - Parâmetros: nenhum.
- **`tabua_mares_listar_portos`** — Lista todos os portos disponíveis em um estado costeiro. Use esta tool para descobrir os portos de um estado antes de consultar a tábua de marés. Args: estado: Sigla do estado em minúsculo (ex: pb, rj, sp, sc). Returns: Tabela com ID, nome do porto e instituição coletora de dados.
  - Parâmetros: `estado` (string; obrigatório).
- **`tabua_mares_porto_mais_proximo`** — Encontra o porto mais próximo de uma coordenada dentro de um estado. Use esta tool quando souber o estado e as coordenadas do usuário. Args: estado: Sigla do estado (ex: pb, rj, sp). lat: Latitude (ex: -7.11509). lng: Longitude (ex: -34.864). Returns: Dados do porto mais próximo.
  - Parâmetros: `estado` (string; obrigatório); `lat` (number; obrigatório); `lng` (number; obrigatório).
- **`tabua_mares_porto_mais_proximo_geral`** — Encontra o porto mais próximo de uma coordenada, independente do estado. Use esta tool quando não souber o estado do usuário, apenas as coordenadas. Args: lat: Latitude (ex: -7.11509). lng: Longitude (ex: -34.864). Returns: Dados do porto mais próximo.
  - Parâmetros: `lat` (number; obrigatório); `lng` (number; obrigatório).
- **`tabua_mares_tabua_mare_por_geolocalizacao`** — Obtém a tábua de marés do porto mais próximo usando coordenadas geográficas. Combina a busca do porto mais próximo com a consulta da tábua de marés em uma única chamada. Ideal quando o usuário informa sua localização. Args: lat: Latitude (ex: -7.11509). lng: Longitude (ex: -34.864). estado: Sigla do estado (ex: pb, rj, sp). mes: Mês desejado (1-12). dias: Dias no formato '1,2,3' ou '1,5-13' (dias específicos e/ou intervalos). Returns: Tábua de marés do porto mais próximo.
  - Parâmetros: `dias` (string; obrigatório); `estado` (string; obrigatório); `lat` (number; obrigatório); `lng` (number; obrigatório); `mes` (integer; obrigatório).

### `tce` — 47 tools

- **`tce_ce_buscar_contratos_ce`** — Busca contratos de um município cearense por período. Dados do SIM do TCE-CE. Inclui objeto, valor total, tipo e vigência do contrato. Args: ctx: Contexto MCP. codigo_municipio: Código do município (ex: "057" para Fortaleza). data_contrato: Data ou intervalo no formato yyyy-mm-dd ou yyyy-mm-dd_yyyy-mm-dd. deslocamento: Offset para paginação. Returns: Lista de contratos com objeto, valor e vigência.
  - Parâmetros: `codigo_municipio` (string; obrigatório); `data_contrato` (string; obrigatório); `deslocamento` (integer; opcional); padrão 0.
- **`tce_ce_buscar_empenhos_ce`** — Busca notas de empenho de um município cearense. Empenhos são o primeiro estágio da despesa pública. Dados do SIM do TCE-CE. Args: ctx: Contexto MCP. codigo_municipio: Código numérico do município (ex: 57 para Fortaleza). data_referencia: Ano-mês no formato yyyymm (ex: 202401 para jan/2024). codigo_orgao: Código do órgão ("01" = Câmara, "02" = Prefeitura). deslocamento: Offset para paginação. Returns: Lista de empenhos com credor, valor e descrição.
  - Parâmetros: `codigo_municipio` (integer; obrigatório); `codigo_orgao` (string; opcional); padrão 02; `data_referencia` (integer; obrigatório); `deslocamento` (integer; opcional); padrão 0.
- **`tce_ce_buscar_licitacoes_ce`** — Busca licitações de um município cearense por período. Dados do SIM (Sistema de Informações Municipais) do TCE-CE. Inclui modalidade, objeto, valor estimado e homologação. Args: ctx: Contexto MCP. codigo_municipio: Código do município (ex: "057" para Fortaleza). Use listar_municipios_ce para obter códigos. data_realizacao: Data ou intervalo no formato yyyy-mm-dd ou yyyy-mm-dd_yyyy-mm-dd (ex: "2024-01-01_2024-12-31"). Returns: Lista de licitações com objeto, modalidade e valores.
  - Parâmetros: `codigo_municipio` (string; obrigatório); `data_realizacao` (string; obrigatório).
- **`tce_ce_listar_municipios_ce`** — Lista os municípios cearenses sob jurisdição do TCE-CE. Retorna código e nome de cada município. O código é usado como parâmetro nas demais consultas. Args: ctx: Contexto MCP. Returns: Lista de municípios com código e nome.
  - Parâmetros: nenhum.
- **`tce_es_buscar_contratacoes_municipios_es`** — Busca contratações de municípios e órgãos capixabas monitorados pelo TCE-ES. Base do Controle Externo com 127 mil registros cobrindo todo o ES. Inclui modalidade, objeto, unidade gestora e valores estimados. Args: ctx: Contexto MCP. q: Texto livre (objeto, unidade gestora, etc.) (opcional). ano_referencia: Ano de referência, ex: 2024 (opcional). esfera: Esfera administrativa, ex: "Municipal", "Estadual" (opcional). deslocamento: Offset para paginação (default: 0). Returns: Lista de contratações com unidade gestora, objeto e valores.
  - Parâmetros: `ano_referencia` (object; opcional); padrão None; `deslocamento` (integer; opcional); padrão 0; `esfera` (object; opcional); padrão None; `q` (object; opcional); padrão None.
- **`tce_es_buscar_contratos_es`** — Busca contratos celebrados pelo TCE-ES (Tribunal de Contas do Espírito Santo). Dados do portal de Aquisições do TCE-ES via dados.es.gov.br. Inclui fornecedor, objeto, vigência e valores. Args: ctx: Contexto MCP. q: Texto livre para busca no objeto/fornecedor (opcional). ano: Filtro por ano do contrato, ex: 2024 (opcional). deslocamento: Offset para paginação (default: 0). Returns: Lista de contratos com fornecedor, objeto e valores.
  - Parâmetros: `ano` (object; opcional); padrão None; `deslocamento` (integer; opcional); padrão 0; `q` (object; opcional); padrão None.
- **`tce_es_buscar_licitacoes_es`** — Busca licitações do próprio TCE-ES (Tribunal de Contas do Espírito Santo). Dados do portal de Aquisições do TCE-ES via dados.es.gov.br. Inclui modalidade, objeto, valores de referência e homologado. Args: ctx: Contexto MCP. q: Texto livre para busca no objeto da licitação (opcional). ano: Filtro por ano do edital, ex: 2024 (opcional). situacao: Filtro por situação, ex: "Homologado", "Em Andamento" (opcional). deslocamento: Offset para paginação (default: 0). Returns: Lista de licitações com modalidade, objeto e valores.
  - Parâmetros: `ano` (object; opcional); padrão None; `deslocamento` (integer; opcional); padrão 0; `q` (object; opcional); padrão None; `situacao` (object; opcional); padrão None.
- **`tce_es_buscar_obras_es`** — Busca obras públicas cadastradas no TCE-ES pelo recurso CKAN oficial ativo de engenharia. Inclui contratado, identificador do contrato/edital, data e situação; a fonte não disponibiliza valor inicial. Args: ctx: Contexto MCP. q: Texto livre (opcional). situacao: Filtro por situação (opcional). deslocamento: Offset para paginação (default: 0).
  - Parâmetros: `deslocamento` (integer; opcional); padrão 0; `q` (object; opcional); padrão None; `situacao` (object; opcional); padrão None.
- **`tce_pa_buscar_conteudo_pa`** — Busca conteúdo informativo do TCE-PA via Pesquisa Integrada. Pesquisa notícias, acervo bibliográfico, ações educacionais, canal YouTube e banco de imagens do TCE-PA. Args: base: Base de dados — "noticias", "acervo", "educacao", "youtube", "imagens". query: Texto de busca (opcional). ano: Filtro por ano (opcional). mes: Filtro por mês 1-12 (opcional, busca textual aproximada). pagina: Página de resultados (padrão: 1, 20 resultados/página). Returns: Tabela com resultados e links para conteúdo.
  - Parâmetros: `ano` (object; opcional); padrão None; `base` (string; opcional); padrão noticias; `mes` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `query` (string; opcional); padrão .
- **`tce_pa_buscar_diario_oficial_pa`** — Busca publicações no Diário Oficial do TCE-PA. Pesquisa atos publicados no Diário Oficial do Tribunal de Contas do Estado do Pará. Os dados estão disponíveis a partir de 2018. Args: ano: Ano da publicação (padrão: 2018, mínimo: 2018). mes: Mês (1-12, opcional). tipo_ato: Tipo de ato para filtrar (opcional). Valores válidos: "Atos de Pessoal para Fins de Registro", "Atos e Normas", "Contratos", "Convênios e Instrumentos Congêneres", "Licitações", "Outros Atos de Pessoal". numero_publicacao: Número específico da publicação (opcional). Returns: Tabela com publicações encontradas.
  - Parâmetros: `ano` (integer; opcional); padrão 2018; `mes` (object; opcional); padrão None; `numero_publicacao` (object; opcional); padrão None; `tipo_ato` (object; opcional); padrão None.
- **`tce_pa_buscar_jurisprudencia_pa`** — Busca jurisprudência e normas do TCE-PA via Pesquisa Integrada. Pesquisa acórdãos, resoluções, portarias, atos, prejulgados e informativos do Tribunal de Contas do Estado do Pará. Args: base: Base de dados — "acordaos", "acordaos-virtual", "resolucoes", "portarias", "atos", "informativos", "prejulgados". query: Texto de busca (opcional). ano: Filtro por ano (opcional). mes: Filtro por mês 1-12 (opcional, busca textual aproximada). pagina: Página de resultados (padrão: 1, 20 resultados/página). Returns: Tabela com resultados e links para documentos PDF.
  - Parâmetros: `ano` (object; opcional); padrão None; `base` (string; opcional); padrão acordaos; `mes` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `query` (string; opcional); padrão .
- **`tce_pa_buscar_sessoes_plenarias_pa`** — Busca sessões plenárias do TCE-PA via Pesquisa Integrada. Pesquisa sessões plenárias, pautas, atas/extratos ou vídeos do Tribunal de Contas do Estado do Pará. Args: tipo: Tipo de dado — "sessoes", "pautas", "atas" ou "videos". query: Texto de busca (opcional). ano: Filtro por ano (opcional). mes: Filtro por mês 1-12 (opcional, busca textual aproximada). pagina: Página de resultados (padrão: 1, 20 resultados/página). Returns: Tabela com sessões encontradas e links para documentos.
  - Parâmetros: `ano` (object; opcional); padrão None; `mes` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `query` (string; opcional); padrão ; `tipo` (string; opcional); padrão sessoes.
- **`tce_pe_buscar_contratos_pe`** — Busca contratos de Pernambuco registrados no TCE-PE. Dados do sistema LICON do TCE-PE. Inclui objeto, valor, fornecedor e unidade gestora. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). municipio: Filtrar por município (ex: "Recife"). cpf_cnpj: Filtrar por CPF/CNPJ do fornecedor. Returns: Lista de contratos com objeto, valor e fornecedor.
  - Parâmetros: `ano` (integer; obrigatório); `cpf_cnpj` (object; opcional); padrão None; `municipio` (object; opcional); padrão None.
- **`tce_pe_buscar_despesas_pe`** — Busca despesas municipais de Pernambuco registradas no TCE-PE. Dados de execução orçamentária do sistema SAGRES do TCE-PE. Inclui empenhos com valores empenhados, liquidados e pagos. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). mes: Mês de referência (1-12). Se omitido, retorna o ano todo. municipio: Filtrar por nome do município. codigo_municipio: Código SAGRES do município. Returns: Lista de despesas com empenho, fornecedor e valores.
  - Parâmetros: `ano` (integer; obrigatório); `codigo_municipio` (object; opcional); padrão None; `mes` (object; opcional); padrão None; `municipio` (object; opcional); padrão None.
- **`tce_pe_buscar_fornecedores_pe`** — Busca fornecedores registrados no TCE-PE. Dados do sistema SAGRES do TCE-PE. Busca parcial por nome ou CPF/CNPJ. Ao menos um filtro é recomendado para evitar resultados excessivos. Args: ctx: Contexto MCP. nome: Busca parcial por nome do fornecedor. cpf_cnpj: Busca parcial por CPF/CNPJ. Returns: Lista de fornecedores com nome e CPF/CNPJ.
  - Parâmetros: `cpf_cnpj` (object; opcional); padrão None; `nome` (object; opcional); padrão None.
- **`tce_pe_buscar_licitacoes_pe`** — Busca licitações de Pernambuco registradas no TCE-PE. Dados do sistema LICON do TCE-PE. Inclui modalidade, objeto, valor estimado e situação da licitação. Args: ctx: Contexto MCP. ano: Ano da licitação (ex: 2024). municipio: Filtrar por município (ex: "Recife"). modalidade: Filtrar por modalidade (ex: "Pregão Eletrônico"). Returns: Lista de licitações com objeto, modalidade e valores.
  - Parâmetros: `ano` (integer; obrigatório); `modalidade` (object; opcional); padrão None; `municipio` (object; opcional); padrão None.
- **`tce_pe_buscar_unidades_pe`** — Busca unidades jurisdicionadas do TCE-PE (prefeituras, câmaras, etc.). Dados do sistema SAGRES do TCE-PE. Retorna código e nome das unidades para uso nas demais consultas. Args: ctx: Contexto MCP. natureza: Tipo de unidade (ex: "prefeitura", "câmara"). municipio: Filtrar por município (ex: "Recife"). Returns: Lista de unidades com código, nome e município.
  - Parâmetros: `municipio` (object; opcional); padrão None; `natureza` (string; opcional); padrão prefeitura.
- **`tce_pi_buscar_prefeitura_pi`** — Busca prefeituras do Piauí por nome. Args: nome: Nome ou parte do nome do município (ex: 'Teresina', 'Picos').
  - Parâmetros: `nome` (string; obrigatório).
- **`tce_pi_consultar_despesas_pi`** — Consulta despesas de um município do Piauí. Retorna o histórico anual de despesas (empenhada, liquidada, paga). Se o exercício for informado, também detalha por função de governo. Args: id_prefeitura: ID da prefeitura no TCE-PI (obtido via buscar_prefeitura_pi). exercicio: Ano do exercício (ex: 2024). Se omitido, retorna histórico.
  - Parâmetros: `exercicio` (object; opcional); padrão None; `id_prefeitura` (integer; obrigatório).
- **`tce_pi_consultar_receitas_pi`** — Consulta receitas de um município do Piauí em determinado exercício. Retorna receitas detalhadas (categoria, origem, valores previstos e arrecadados). Args: id_prefeitura: ID da prefeitura no TCE-PI. exercicio: Ano do exercício (ex: 2024).
  - Parâmetros: `exercicio` (integer; obrigatório); `id_prefeitura` (integer; obrigatório).
- **`tce_pi_listar_orgaos_pi`** — Lista órgãos estaduais do Piauí em determinado exercício. Retorna a lista de órgãos/entidades estaduais registrados no TCE-PI. Args: exercicio: Ano do exercício (ex: 2024).
  - Parâmetros: `exercicio` (integer; obrigatório).
- **`tce_pi_listar_prefeituras_pi`** — Lista todas as prefeituras (municípios) do estado do Piauí. Retorna nome, código IBGE e links dos 224 municípios piauienses registrados no TCE-PI.
  - Parâmetros: nenhum.
- **`tce_rj_buscar_compras_diretas`** — Busca compras diretas (dispensas e inexigibilidades) no RJ. Compras sem licitação dos municípios fluminenses, incluindo dispensas de licitação e inexigibilidades com fundamentação legal. Args: ctx: Contexto MCP. ano: Ano de referência. municipio: Nome do município em MAIÚSCULAS (ex: "NITEROI"). inicio: Offset para paginação. limite: Quantidade máxima de resultados. Returns: Lista de compras diretas com fornecedor e valores.
  - Parâmetros: `ano` (object; opcional); padrão None; `inicio` (integer; opcional); padrão 0; `limite` (integer; opcional); padrão 50; `municipio` (object; opcional); padrão None.
- **`tce_rj_buscar_concessoes`** — Busca concessões públicas municipais no RJ. PPPs, concessões de transporte, iluminação pública, água e esgoto e demais serviços públicos delegados nos municípios fluminenses. Args: ctx: Contexto MCP. municipio: Nome do município para filtrar (MAIÚSCULAS). Returns: Lista de concessões com concessionário, objeto e valores.
  - Parâmetros: `municipio` (object; opcional); padrão None.
- **`tce_rj_buscar_contratos_municipio`** — Busca contratos municipais no Estado do Rio de Janeiro. Contratos firmados pelos 92 municípios fluminenses com fornecedores, incluindo valores, vigência e objeto contratado. Args: ctx: Contexto MCP. ano: Ano do contrato (ex: 2024). municipio: Nome do município em MAIÚSCULAS (ex: "NITEROI"). inicio: Offset para paginação. limite: Quantidade máxima de resultados. Returns: Lista de contratos com fornecedor, objeto e valores.
  - Parâmetros: `ano` (object; opcional); padrão None; `inicio` (integer; opcional); padrão 0; `limite` (integer; opcional); padrão 50; `municipio` (object; opcional); padrão None.
- **`tce_rj_buscar_licitacoes`** — Busca licitações municipais no Estado do Rio de Janeiro. Dados de processos licitatórios dos 92 municípios fluminenses, incluindo modalidade, objeto, valor estimado e situação. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). municipio: Nome do município em MAIÚSCULAS (ex: "NITEROI"). inicio: Offset para paginação. limite: Quantidade máxima de resultados. Returns: Lista de licitações com objeto, modalidade e valores.
  - Parâmetros: `ano` (object; opcional); padrão None; `inicio` (integer; opcional); padrão 0; `limite` (integer; opcional); padrão 50; `municipio` (object; opcional); padrão None.
- **`tce_rj_buscar_obras_paralisadas`** — Busca obras públicas paralisadas no Estado do Rio de Janeiro. Lista todas as obras paralisadas (estaduais e municipais) com motivo da paralisação, tempo parado, valor do contrato e situação. Dados fundamentais para fiscalização de investimentos públicos. Args: ctx: Contexto MCP. Returns: Lista de obras paralisadas com motivo e valores.
  - Parâmetros: nenhum.
- **`tce_rj_buscar_penalidades`** — Busca penalidades e ressarcimentos aplicados pelo TCE-RJ a municípios. Multas e débitos impostos pelo Tribunal de Contas a gestores municipais por irregularidades na gestão pública. Args: ctx: Contexto MCP. tipo: Tipo de penalidade: "multa" ou "debito". Returns: Lista de penalidades com valores e processos.
  - Parâmetros: `tipo` (object; opcional); padrão None.
- **`tce_rj_buscar_prestacao_contas`** — Busca prestação de contas dos municípios do RJ. Resultado da análise das contas dos prefeitos pelo TCE-RJ, indicando parecer favorável ou desfavorável. Args: ctx: Contexto MCP. Returns: Lista de municípios com indicador de prestação de contas.
  - Parâmetros: nenhum.
- **`tce_rn_buscar_contratos_rn`** — Busca contratos de uma unidade no TCE-RN. Dados do Anexo 13 do SIAI. Inclui objeto, valor, contratado e vigência. Use considerar_hierarquia=True para incluir sub-órgãos. Args: ctx: Contexto MCP. id_unidade: ID da unidade jurisdicionada. considerar_hierarquia: Incluir sub-órgãos (padrão: False). Returns: Lista de contratos com objeto, valor e contratado.
  - Parâmetros: `considerar_hierarquia` (boolean; opcional); padrão False; `id_unidade` (integer; obrigatório).
- **`tce_rn_buscar_despesas_rn`** — Busca despesas orçamentárias de uma unidade no TCE-RN. Dados do balanço orçamentário (Anexo 01) com valores de dotação, empenho, liquidação e pagamento por elemento de despesa. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). bimestre: Bimestre (1-6). id_unidade: ID da unidade (obtido via listar_jurisdicionados_rn). Returns: Lista de despesas com valores por elemento.
  - Parâmetros: `ano` (integer; obrigatório); `bimestre` (integer; obrigatório); `id_unidade` (integer; obrigatório).
- **`tce_rn_buscar_licitacoes_rn`** — Busca licitações públicas de uma unidade no TCE-RN. Dados do Anexo 38 do SIAI. Requer o ID da unidade (obtido via listar_jurisdicionados_rn) e um período de datas. Args: ctx: Contexto MCP. id_unidade: ID da unidade jurisdicionada. data_inicio: Data inicial (formato yyyy-MM-dd, ex: "2024-01-01"). data_fim: Data final (formato yyyy-MM-dd, ex: "2024-12-31"). Returns: Lista de licitações com modalidade, objeto e valores.
  - Parâmetros: `data_fim` (string; obrigatório); `data_inicio` (string; obrigatório); `id_unidade` (integer; obrigatório).
- **`tce_rn_buscar_receitas_rn`** — Busca receitas orçamentárias de uma unidade no TCE-RN. Dados do balanço orçamentário (Anexo 01) com valores previstos e realizados por natureza de receita. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). bimestre: Bimestre (1-6). id_unidade: ID da unidade (obtido via listar_jurisdicionados_rn). Returns: Lista de receitas com valores previstos e realizados.
  - Parâmetros: `ano` (integer; obrigatório); `bimestre` (integer; obrigatório); `id_unidade` (integer; obrigatório).
- **`tce_rn_listar_jurisdicionados_rn`** — Lista entidades jurisdicionadas pelo TCE-RN. Dados do sistema SIAI do TCE-RN. Retorna o identificador da unidade, necessário para as demais consultas (despesas, receitas, licitações). Args: ctx: Contexto MCP. Returns: Lista de entidades com identificador, nome e CNPJ.
  - Parâmetros: nenhum.
- **`tce_rs_buscar_datasets_rs`** — Busca datasets no portal de dados abertos do TCE-RS. O portal CKAN do TCE-RS possui ~69.000 datasets organizados em 16 grupos: despesa, receita, licitacoes, contratos, decisoes, educacao, saude, previdencia, gestao-fiscal, ouvidoria, entre outros. Args: ctx: Contexto MCP. query: Termo de busca (ex: "consolidado 2024", "licitacoes recife"). grupo: Filtrar por grupo (ex: "despesa", "licitacoes", "contratos"). limite: Máximo de resultados (1-50, padrão 10). Returns: Lista de datasets com título, grupo e link para download.
  - Parâmetros: `grupo` (object; opcional); padrão None; `limite` (integer; opcional); padrão 10; `query` (string; obrigatório).
- **`tce_rs_buscar_gestao_fiscal_rs`** — Busca dados de gestão fiscal (LRF) dos municípios do RS. Dados do TCE-RS sobre a Lei de Responsabilidade Fiscal: receita corrente líquida, despesa com pessoal, dívida consolidada, operações de crédito, e gastos com educação (MDE) e saúde (ASPS). Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). municipio: Filtrar por nome do município (busca parcial). Returns: Lista de municípios com dados de gestão fiscal.
  - Parâmetros: `ano` (integer; obrigatório); `municipio` (object; opcional); padrão None.
- **`tce_rs_buscar_indices_educacao_rs`** — Busca índices de aplicação em educação dos municípios do RS. Dados do TCE-RS sobre o cumprimento do mínimo constitucional de 25% em Manutenção e Desenvolvimento do Ensino (MDE). Útil para verificar se municípios estão cumprindo a obrigação legal. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). municipio: Filtrar por nome do município (busca parcial). Returns: Lista de municípios com índice de educação.
  - Parâmetros: `ano` (integer; obrigatório); `municipio` (object; opcional); padrão None.
- **`tce_rs_buscar_indices_saude_rs`** — Busca índices de aplicação em saúde dos municípios do RS. Dados do TCE-RS sobre o cumprimento do mínimo constitucional de 15% em Ações e Serviços Públicos de Saúde (ASPS). Útil para verificar se municípios estão cumprindo a obrigação legal. Args: ctx: Contexto MCP. ano: Ano de referência (ex: 2024). municipio: Filtrar por nome do município (busca parcial). Returns: Lista de municípios com índice de saúde.
  - Parâmetros: `ano` (integer; obrigatório); `municipio` (object; opcional); padrão None.
- **`tce_rs_listar_municipios_rs`** — Lista os municípios do Rio Grande do Sul registrados no TCE-RS. Dados de referência do portal de dados abertos do TCE-RS. Retorna código, nome e código IBGE de cada município. Args: ctx: Contexto MCP. Returns: Lista de municípios do RS com códigos.
  - Parâmetros: nenhum.
- **`tce_sc_listar_municipios_sc`** — Lista os municípios de Santa Catarina registrados no TCE-SC. Dados de referência do Portal da Transparência do TCE-SC. Retorna código IBGE e nome de cada município. Args: ctx: Contexto MCP. Returns: Lista de municípios de SC com código IBGE.
  - Parâmetros: nenhum.
- **`tce_sc_listar_unidades_gestoras_sc`** — Lista unidades gestoras de Santa Catarina no TCE-SC. Inclui prefeituras, câmaras, autarquias, consórcios e órgãos estaduais. Pode filtrar por nome do município. Args: ctx: Contexto MCP. municipio: Filtrar por nome do município (busca parcial). Returns: Lista de unidades gestoras com código, nome e município.
  - Parâmetros: `municipio` (object; opcional); padrão None.
- **`tce_sp_consultar_despesas_sp`** — Consulta despesas de um município paulista em um mês específico. Retorna empenhos, pagamentos e anulações com fornecedor e valor. Dados do sistema Audesp do TCE-SP desde 2014. Args: ctx: Contexto MCP. municipio: Slug do município (ex: "campinas", "sao-paulo"). Use listar_municipios_sp para obter slugs válidos. exercicio: Ano fiscal (2014 a atual, ex: 2025). mes: Mês (1 a 12). Returns: Lista de despesas com fornecedor, evento e valor.
  - Parâmetros: `exercicio` (integer; obrigatório); `mes` (integer; obrigatório); `municipio` (string; obrigatório).
- **`tce_sp_consultar_receitas_sp`** — Consulta receitas de um município paulista em um mês específico. Retorna arrecadação por fonte de recurso, alinea e subalinea. Dados do sistema Audesp do TCE-SP desde 2014. Args: ctx: Contexto MCP. municipio: Slug do município (ex: "campinas", "sao-paulo"). Use listar_municipios_sp para obter slugs válidos. exercicio: Ano fiscal (2014 a atual, ex: 2025). mes: Mês (1 a 12). Returns: Lista de receitas com fonte, classificação e valor.
  - Parâmetros: `exercicio` (integer; obrigatório); `mes` (integer; obrigatório); `municipio` (string; obrigatório).
- **`tce_sp_listar_municipios_sp`** — Lista os 645 municípios paulistas sob jurisdição do TCE-SP. Retorna nome completo e slug (usado como parâmetro nas demais tools). Dados estáticos — não muda entre consultas. Args: ctx: Contexto MCP. Returns: Lista de municípios com slug e nome completo.
  - Parâmetros: nenhum.
- **`tce_to_buscar_pessoas_to`** — Busca pessoas com processos no TCE-TO. Pesquisa por nome ou CPF (parcial) no sistema e-Contas. Retorna as pessoas encontradas e seus processos vinculados. Ao menos um filtro (nome ou codigo) é obrigatório. Args: ctx: Contexto MCP. nome: Nome da pessoa (busca parcial). codigo: CPF (busca parcial). Returns: Lista de pessoas com processos vinculados.
  - Parâmetros: `codigo` (object; opcional); padrão None; `nome` (object; opcional); padrão None.
- **`tce_to_consultar_processo_to`** — Consulta detalhes de um processo no TCE-TO. Retorna informações do processo: assunto, entidade de origem, departamento atual, complemento e distribuição. Args: ctx: Contexto MCP. numero: Número do processo. ano: Ano do processo. Returns: Detalhes do processo.
  - Parâmetros: `ano` (integer; obrigatório); `numero` (integer; obrigatório).
- **`tce_to_listar_pautas_to`** — Lista pautas de sessões do TCE-TO. Retorna as pautas mais recentes (sessões ordinárias, virtuais, por videoconferência) das câmaras e do plenário do TCE-TO. Args: ctx: Contexto MCP. tamanho: Número de pautas a retornar (padrão: 10). Returns: Lista de pautas com data, tipo e origem.
  - Parâmetros: `tamanho` (integer; opcional); padrão 10.

### `tcu` — 9 tools

- **`tcu_calcular_debito`** — Calcula débito atualizado com correção monetária pela variação SELIC. Usa a calculadora pública do TCU para atualizar valores de débitos com correção monetária e juros de mora. Args: data_atualizacao: Data para atualização do valor (DD/MM/AAAA). data_fato: Data do fato gerador do débito (DD/MM/AAAA). valor_original: Valor original do débito em reais. aplica_juros: Se deve aplicar juros de mora (padrão: True). Returns: Resultado do cálculo com valor original, correção e total.
  - Parâmetros: `aplica_juros` (boolean; opcional); padrão True; `data_atualizacao` (string; obrigatório); `data_fato` (string; obrigatório); `valor_original` (number; obrigatório).
- **`tcu_consultar_acordaos`** — Consulta acórdãos (decisões colegiadas) do TCU. Acórdãos são decisões dos colegiados do TCU (Plenário, 1ª e 2ª Câmaras). Retorna título, relator, colegiado, data da sessão e sumário. Aceita filtros opcionais para refinar a busca. Quando filtros são usados, busca um lote maior da API e filtra localmente. Args: quantidade: Quantidade de acórdãos a exibir (padrão: 10). inicio: Índice inicial para paginação (padrão: 0). colegiado: Filtrar por colegiado ('Plenário', '1ª Câmara' ou '2ª Câmara'). relator: Filtrar por nome do relator (case-insensitive, busca parcial). ano: Filtrar por ano do acórdão (ex: '2026'). busca: Busca textual no sumário e título (case-insensitive, busca parcial). Returns: Tabela com os acórdãos encontrados.
  - Parâmetros: `ano` (object; opcional); padrão None; `busca` (object; opcional); padrão None; `colegiado` (object; opcional); padrão None; `inicio` (integer; opcional); padrão 0; `quantidade` (integer; opcional); padrão 10; `relator` (object; opcional); padrão None.
- **`tcu_consultar_cadirreg`** — Consulta pessoa no CADIRREG — Cadastro de Responsáveis com Contas Irregulares. Verifica se uma pessoa (por CPF) possui contas julgadas irregulares pelo TCU. Retorna vazio se o CPF não constar no cadastro. Args: cpf: CPF da pessoa (somente números, sem formatação). Returns: Dados do cadastro ou mensagem de não encontrado.
  - Parâmetros: `cpf` (string; obrigatório).
- **`tcu_consultar_certidoes`** — Consulta certidões consolidadas de pessoa jurídica junto ao TCU, CNJ e CGU. Verifica a situação de uma empresa em 4 cadastros simultaneamente: - TCU: Licitantes Inidôneos - CNJ: CNIA (Condenações Cíveis por Improbidade) - CGU: CEIS (Empresas Inidôneas e Suspensas) - CGU: CNEP (Empresas Punidas) Args: cnpj: CNPJ da empresa (somente números, sem formatação). Returns: Resultado consolidado das certidões.
  - Parâmetros: `cnpj` (string; obrigatório).
- **`tcu_consultar_inabilitados`** — Consulta pessoas inabilitadas para exercer cargo/função pública pelo TCU. Inabilitados são pessoas que foram proibidas pelo TCU de exercer cargo em comissão ou função de confiança na Administração Pública Federal. Pode buscar todos os inabilitados ou filtrar por CPF específico. Args: cpf: CPF (somente números) para buscar pessoa específica. Se omitido, lista todos. limite: Quantidade de registros por página (padrão: 25). inicio: Deslocamento para paginação (padrão: 0). Returns: Tabela com os inabilitados encontrados.
  - Parâmetros: `cpf` (object; opcional); padrão None; `inicio` (integer; opcional); padrão 0; `limite` (integer; opcional); padrão 25.
- **`tcu_consultar_inidoneos`** — Consulta licitantes declarados inidôneos pelo TCU. Inidôneos são empresas ou pessoas que foram declaradas inidôneas pelo TCU e estão impedidas de participar de licitações na Administração Pública. Pode buscar todos os inidôneos ou filtrar por CPF/CNPJ específico. Args: cpf_cnpj: CPF ou CNPJ (somente números) para buscar. Se omitido, lista todos. limite: Quantidade de registros por página (padrão: 25). inicio: Deslocamento para paginação (padrão: 0). Returns: Tabela com os licitantes inidôneos encontrados.
  - Parâmetros: `cpf_cnpj` (object; opcional); padrão None; `inicio` (integer; opcional); padrão 0; `limite` (integer; opcional); padrão 25.
- **`tcu_consultar_pautas_sessao`** — Consulta pautas de sessões de julgamento do TCU. Retorna processos pautados para julgamento nos colegiados do TCU (Plenário, 1ª Câmara, 2ª Câmara). A API retorna todos os registros, por isso filtros são recomendados. Args: colegiado: Filtrar por colegiado ('Plenário', '1ª Câmara' ou '2ª Câmara'). relator: Filtrar por nome do relator (case-insensitive, busca parcial). numero_processo: Filtrar por número do processo (busca parcial). tipo_processo: Filtrar por tipo de processo (ex: 'TOMADA DE CONTAS', 'APOSENTADORIA'). limite: Quantidade máxima de registros a exibir (padrão: 20). Returns: Tabela com as pautas encontradas.
  - Parâmetros: `colegiado` (object; opcional); padrão None; `limite` (integer; opcional); padrão 20; `numero_processo` (object; opcional); padrão None; `relator` (object; opcional); padrão None; `tipo_processo` (object; opcional); padrão None.
- **`tcu_consultar_pedidos_congresso`** — Consulta solicitações e pedidos do Congresso Nacional ao TCU. Inclui requerimentos (REQ) e solicitações de informação (SIT) feitos por parlamentares ao Tribunal de Contas da União. Args: numero_processo: Número do processo TCU para buscar pedido específico. pagina: Página dos resultados (padrão: 0). Returns: Tabela com os pedidos encontrados.
  - Parâmetros: `numero_processo` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 0.
- **`tcu_consultar_termos_contratuais`** — Consulta termos contratuais (contratos) firmados pelo próprio TCU. Retorna contratos, aditamentos e termos contratuais do tribunal. A API retorna todos os registros (~3800+), por isso é possível filtrar por ano e/ou nome do fornecedor. Args: ano: Ano do contrato para filtrar (ex: 2025). fornecedor: Parte do nome do fornecedor para filtrar (case-insensitive). limite: Quantidade máxima de registros a exibir (padrão: 20). Returns: Tabela com os termos contratuais encontrados.
  - Parâmetros: `ano` (object; opcional); padrão None; `fornecedor` (object; opcional); padrão None; `limite` (integer; opcional); padrão 20.

### `transferegov` — 5 tools

- **`transferegov_buscar_emenda_por_autor`** — Busca emendas pix por nome do parlamentar autor. Pesquisa emendas parlamentares do tipo transferência especial pelo nome (ou parte do nome) do autor da emenda. Args: nome_autor: Nome ou parte do nome do parlamentar (ex: "Lira"). ano: Ano do plano de ação (opcional, ex: 2024). pagina: Página de resultados (padrão: 1). Returns: Tabela com emendas do autor encontradas.
  - Parâmetros: `ano` (object; opcional); padrão None; `nome_autor` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`transferegov_buscar_emendas_pix`** — Lista transferências especiais (emendas pix) do TransfereGov. Consulta emendas parlamentares do tipo transferência especial (popularmente conhecidas como "emendas pix"), que são repasses diretos da União para estados e municípios sem convênio. Args: ano: Ano do plano de ação (ex: 2024). uf: UF do beneficiário (ex: PI, SP). pagina: Página de resultados (padrão: 1). Returns: Tabela com emendas pix encontradas.
  - Parâmetros: `ano` (object; opcional); padrão None; `pagina` (integer; opcional); padrão 1; `uf` (object; opcional); padrão None.
- **`transferegov_detalhe_emenda`** — Detalha uma emenda pix (transferência especial) por ID do plano de ação. Retorna informações completas de uma transferência especial, incluindo valores de custeio e investimento. Args: id_plano_acao: ID do plano de ação no TransfereGov. Returns: Detalhes da emenda.
  - Parâmetros: `id_plano_acao` (integer; obrigatório).
- **`transferegov_emendas_por_municipio`** — Busca emendas pix destinadas a um município específico. Pesquisa transferências especiais (emendas pix) pelo nome do município beneficiário. Args: nome_municipio: Nome ou parte do nome do município (ex: "Teresina"). ano: Ano do plano de ação (opcional, ex: 2024). pagina: Página de resultados (padrão: 1). Returns: Tabela com emendas destinadas ao município.
  - Parâmetros: `ano` (object; opcional); padrão None; `nome_municipio` (string; obrigatório); `pagina` (integer; opcional); padrão 1.
- **`transferegov_resumo_emendas_ano`** — Lista emendas pix de um ano para visão geral. Retorna uma visão geral das transferências especiais (emendas pix) realizadas em um determinado ano. Args: ano: Ano do plano de ação (ex: 2024). pagina: Página de resultados (padrão: 1). Returns: Tabela com emendas do ano.
  - Parâmetros: `ano` (integer; obrigatório); `pagina` (integer; opcional); padrão 1.

### `tse` — 15 tools

- **`tse_anos_eleitorais`** — Lista ciclos ativos no CDN do TSE e informa cobertura histórica adicional da totalização presidencial nacional de 2022. Não representa todos os arquivos históricos do Portal de Dados Abertos.
  - Parâmetros: nenhum.
- **`tse_apuracao_status`** — Mostra o status da apuração de uma eleição. Retorna percentual de seções apuradas, total de eleitores, comparecimento e abstenções. Args: ano: Ano da eleição. cargo: Nome do cargo. uf: Sigla do estado ou "br" para nacional. Default: "br". turno: Turno da eleição. Default: 1. Returns: Resumo do status da apuração.
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (string; obrigatório); `turno` (integer; opcional); padrão 1; `uf` (string; opcional); padrão br.
- **`tse_buscar_candidato`** — Consulta ficha pública de candidatura pelo SQ_CANDIDATO nos arquivos oficiais do TSE (2022/2024/2026). Retorna nome, cargo, número, partido, município/UF e situação, sem CPF/email. Args: ano, municipio, eleicao_id, candidato_id.
  - Parâmetros: `ano` (integer; obrigatório); `candidato_id` (integer; obrigatório); `eleicao_id` (integer; obrigatório); `municipio` (integer; obrigatório).
- **`tse_consultar_prestacao_contas`** — Consulta prestação de contas de campanha. A API DivulgaCand responde HTTP 403 no runtime atual; a tool informa o bloqueio e aponta o dataset oficial, sem retornar totais não confirmados. Args: eleicao_id, ano, municipio, cargo, candidato_id.
  - Parâmetros: `ano` (integer; obrigatório); `candidato_id` (integer; obrigatório); `cargo` (integer; obrigatório); `eleicao_id` (integer; obrigatório); `municipio` (integer; obrigatório).
- **`tse_listar_candidatos`** — Lista candidaturas por ano, município, pleito e cargo usando os CSVs oficiais do TSE (2022/2024/2026). Retorna uma lista curta com situação e ID para abrir a ficha. Args: ano, municipio (código TSE), eleicao_id, cargo.
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (integer; obrigatório); `eleicao_id` (integer; obrigatório); `municipio` (integer; obrigatório).
- **`tse_listar_cargos`** — Lista os cargos disponíveis em um município para uma eleição. Use o ID da eleição obtido com listar_eleicoes() e o código do município (código IBGE ou TSE). Args: eleicao_id: ID da eleição (ex: 2030402020). municipio: Código do município (ex: 35157 para Feira de Santana). Returns: Tabela com cargos e quantidade de candidatos.
  - Parâmetros: `eleicao_id` (integer; obrigatório); `municipio` (integer; obrigatório).
- **`tse_listar_eleicoes`** — Lista os pleitos do CDN ativo e indica o arquivo histórico de resultados presidenciais nacionais de 2022. Não apresenta todos os pleitos históricos já arquivados.
  - Parâmetros: nenhum.
- **`tse_listar_eleicoes_suplementares`** — Lista eleições suplementares de um estado em um ano específico. Eleições suplementares ocorrem quando eleições regulares são anuladas ou quando há vacância de cargo eletivo. Args: ano: Ano da eleição (ex: 2020, 2022). uf: Sigla do estado (ex: SP, RJ, MG). Returns: Tabela com eleições suplementares encontradas.
  - Parâmetros: `ano` (integer; obrigatório); `uf` (string; obrigatório).
- **`tse_listar_estados_suplementares`** — Lista estados que tiveram eleições suplementares em um ano. Útil para descobrir quais UFs tiveram eleições suplementares antes de consultar os detalhes com listar_eleicoes_suplementares(). Args: ano: Ano para consulta (ex: 2020, 2022). Returns: Lista de siglas de estados com eleições suplementares.
  - Parâmetros: `ano` (integer; obrigatório).
- **`tse_listar_municipios_eleitorais`** — Lista municípios eleitorais de uma UF com códigos TSE e IBGE. Retorna até 30 nomes por padrão; informe `municipio` para filtrar por nome ou código e localizar o código TSE que a consulta municipal exige. Args: ano, uf, turno (padrão 1), municipio (texto/código parcial opcional).
  - Parâmetros: `ano` (integer; obrigatório); `municipio` (string; opcional); `turno` (integer; opcional); padrão 1; `uf` (string; obrigatório).
- **`tse_mapa_resultado_estados`** — Mostra o mais votado por UF com votos e percentual. Usa os JSON oficiais atuais do TSE e retorna uma linha por UF com fonte; evita somar eleições municipais por estado. Args: ano, cargo, turno (padrão 1).
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (string; obrigatório); `turno` (integer; opcional); padrão 1.
- **`tse_resultado_eleicao`** — Consulta resultado municipal por ano, município TSE, código de pleito e cargo. Para 2022, informa a limitação de consulta ao arquivo histórico em vez de retornar zero. Args: ano, municipio, eleicao_id, cargo.
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (integer; obrigatório); `eleicao_id` (integer; obrigatório); `municipio` (integer; obrigatório).
- **`tse_resultado_nacional`** — Consulta totalização nacional oficial por ano, turno e cargo; aceita variantes usuais de cargo. Em 2022, a totalização presidencial é lida do ZIP histórico oficial do TSE; cargos estaduais/federais devem ser consultados por UF. Resposta curta com fonte.
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (string; obrigatório); `turno` (integer; opcional); padrão 1.
- **`tse_resultado_por_estado`** — Consulta totalização estadual no CDN ativo do TSE com votos, percentual e fonte clicável. Para eleições municipais, consulte município. Resultados estaduais de 2022 estão no dataset histórico oficial e não são agregados nesta ferramenta.
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (string; obrigatório); `turno` (integer; opcional); padrão 1; `uf` (string; obrigatório).
- **`tse_resultado_por_municipio`** — Consulta totalização municipal no CDN oficial do TSE; usa código TSE com 5 dígitos obtido pela busca de município. Resposta curta com votos, situação e fonte. Resultados municipais de 2022 estão no dataset histórico e não são agregados nesta ferramenta.
  - Parâmetros: `ano` (integer; obrigatório); `cargo` (string; obrigatório); `cod_tse` (string; obrigatório); `turno` (integer; opcional); padrão 1; `uf` (string; obrigatório).


### `datajud` — 12 tools (schemas ativos do servidor)
- **`datajud_buscar_processos`** — Busca processos judiciais na API pública do DataJud (CNJ). Parâmetros: `query` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp"); `tamanho` (integer; opcional, padrão 10).
- **`datajud_buscar_processo_por_numero`** — Busca um processo específico pelo número unificado (NPU). Parâmetros: `numero_processo` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp").
- **`datajud_buscar_processos_por_classe`** — Busca processos por classe processual. Parâmetros: `classe` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp"); `tamanho` (integer; opcional, padrão 10).
- **`datajud_buscar_processos_por_assunto`** — Busca processos por assunto/tema. Parâmetros: `assunto` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp"); `tamanho` (integer; opcional, padrão 10).
- **`datajud_buscar_processos_por_orgao`** — Busca processos por órgão julgador (vara, câmara, turma). Parâmetros: `orgao_julgador` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp"); `tamanho` (integer; opcional, padrão 10).
- **`datajud_buscar_processos_avancado`** — Busca avançada de processos com filtros por código e paginação. Parâmetros: `tribunal` (string; opcional, padrão "tjsp"); `classe_codigo` (integer; opcional); `orgao_codigo` (integer; opcional); `tamanho` (integer; opcional, padrão 10); `search_after` (string; opcional).
- **`datajud_consultar_movimentacoes`** — Consulta movimentações de um processo judicial. Parâmetros: `numero_processo` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp").
- **`datajud_buscar_medidas_protetivas`** — Busca Medidas Protetivas de Urgência (MPU) na base do DataJud. Parâmetros: `tribunal` (string; opcional, padrão "tjsp"); `data_inicio` (string; opcional); `data_fim` (string; opcional); `lei` (string; opcional, padrão "ambas"); `size` (integer; opcional, padrão 10).
- **`datajud_buscar_mpu_concedidas`** — Busca MPUs com decisão de concessão (total ou parcial). Parâmetros: `tribunal` (string; opcional, padrão "tjsp"); `data_inicio` (string; opcional); `data_fim` (string; opcional); `destinatario` (string; opcional, padrão "todos"); `size` (integer; opcional, padrão 10).
- **`datajud_buscar_mpu_por_tipo`** — Busca MPUs por tipo de medida protetiva. Parâmetros: `tribunal` (string; opcional, padrão "tjsp"); `tipo_medida` (string; opcional, padrão "afastamento_lar"); `data_inicio` (string; opcional); `data_fim` (string; opcional); `size` (integer; opcional, padrão 10).
- **`datajud_estatisticas_mpu`** — Estatísticas agregadas de Medidas Protetivas de Urgência. Parâmetros: `tribunal` (string; opcional); `ano` (integer; opcional).
- **`datajud_timeline_mpu`** — Timeline de movimentos de MPU de um processo específico. Parâmetros: `numero_processo` (string; obrigatório); `tribunal` (string; opcional, padrão "tjsp").
