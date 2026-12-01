---
name: mcp-brasil
description: "Dados públicos do Brasil: IBGE, TSE, Câmara, Pix, SUS."
version: 1.0.0
author: Thierry Braga (thierrybraga), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [MCP, Brasil, Dados-Publicos, Governo, IBGE, TSE, Transparencia, Telegram]
    category: research
    related_skills: [grounded-citations, tars-missao]
---

# Dados públicos do Brasil (MCP Brasil)

Procedimento para consultar o servidor `mcp-brasil` (cerca de 550 ferramentas de leitura, de 70 fontes oficiais) e responder no Telegram. Substitui a antiga `public-data-retrieval-workflow`.

## When to Use

- Qualquer pedido de dado público brasileiro: população, PIB, eleições, deputados e senadores, gastos públicos, contratos, Pix, saúde, educação, segurança pública, clima e queimadas, combustíveis, aviação, jurisprudência.
- Não use para notícias do dia (use busca web) nem para dado pessoal de alguém (FGTS, INSS, CPF de terceiros).

## Procedure

1. **Descobrir.** `tool_search` em português, com 2 a 5 termos: domínio + assunto + ação (`"camara despesas deputado"`, `"tse resultado municipio"`, `"ibge populacao municipio"`). Pedido com dois domínios: uma busca por objetivo, nunca uma lista de palavras soltas.
2. **Sem resultado:** uma única reformulação com outros termos. Se ainda faltar, procure uma linha no índice com `search_files` em `/opt/data/TOOLS.md` (domínio ou alias) antes de concluir que a ferramenta não existe.
3. **Ler o contrato.** `tool_describe` com o nome exato que o `tool_search` devolveu (`mcp__mcp_brasil__...`). Use só os parâmetros do schema; peça ao operador apenas filtros obrigatórios que faltam. Não dispare chamada vazia para adivinhar parâmetro.
4. **Chamar.** `tool_call` com o nome completo. Em fluxo busca → detalhe, passe à segunda ferramenta só o identificador devolvido pela primeira.
5. **Várias leituras de uma vez** (ex.: 3 municípios, 4 deputados): prefira `executar_lote` do próprio MCP Brasil, que roda as consultas em paralelo numa chamada. Descreva-o antes, como qualquer ferramenta; dentro do lote, cada consulta usa o nome sem o prefixo (`camara_buscar_proposicao`, não `mcp__mcp_brasil__camara_buscar_proposicao`).
6. **Responder** no formato abaixo.

## Rotas conhecidas

- **População ou indicador de município:** `ibge_consultar_agregado` com `indicador='populacao'` e `municipio='<código IBGE de 7 dígitos>'`. Sem o código, ache-o antes com `ibge_buscar_municipios`. Ex.: Senhora de Oliveira/MG = `3166006`. Não use a web como substituto se o MCP estiver conectado.
- **Senado:** `senado_perfil_senador_completo` com o código da busca por nome; matéria com `senado_consultar_materia` e um texto único como `PL 1000/2024`. Não envie `queries` para `senado_buscar_materia`.
- **Câmara:** ID pela busca de deputados; gastos com `camara_consultar_gastos` e um texto com ID e período (`deputado 74646, janeiro de 2024`); perfil com `camara_perfil_deputado_completo`.
- **Pix:** `pix_transacoes_por_municipio` (município/UF), `pix_estatisticas_nacionais` (país), `pix_contestacoes_fraudes_med` (contestações/MED). São agregados: nunca descreva como transações individuais nem como fraude confirmada.
- **Contratos federais:** `compras_contratosgovbr_empenhos_contrato`, `..._faturas_contrato`, `..._historico_contrato`, `..._terceirizados_contrato`.

## Formato no Telegram

1. Título curto e resumo direto em até 2 frases.
2. Período ou data de referência devolvidos pela ferramenta.
3. Dados em lista curta, no máximo 10 itens. Tabela só com até 3 colunas; registros largos viram blocos curtos (nome em destaque, campos em linhas). Diga quantos registros vieram e quantos mostrou; ofereça continuar.
4. Fonte: órgão + link Markdown só se a URL veio literal da ferramenta ou de página oficial verificada. Sem URL verificável, cite o órgão e diga que o link não veio. Nunca cite "MCP Brasil" como fonte.
5. Observação de cobertura ou defasagem só quando muda a leitura do dado.

Nada de JSON bruto, nome interno de ferramenta, erro HTTP ou rótulo de modo na resposta.

## Pitfalls

- **Falha não é zero.** Se a chamada falhar, diga em uma frase a limitação (parâmetro, autenticação, fora do ar, tempo esgotado) e ofereça a fonte oficial. Nunca afirme que o dado não existe nem preencha com número de memória.
- **"is not a known tool name":** o servidor reconectou; refaça o `tool_search` e use o nome devolvido. Não repita a mesma chamada às cegas.
- **Gastos parlamentares:** não confunda limite de cota com despesa realizada; total só se a ferramenta informar ou a lista estiver completa.
- **Dados pessoais:** não reidentifique pessoas nem contorne mascaramento. Cuidado redobrado com saúde, eleições e processos. Nada de perfilamento.
- **Sem conselho definitivo** jurídico, médico ou financeiro: aponte o órgão e a publicação primária.
- **Dado agregado demais** (só UF ou país): diga isso. Use a web apenas para contexto, marcando o que veio de onde.

## Verification

- Toda afirmação numérica veio de um retorno de ferramenta desta conversa.
- A resposta tem período e fonte (órgão, e link quando verificável).
- Nenhum parâmetro fora do schema foi usado.
