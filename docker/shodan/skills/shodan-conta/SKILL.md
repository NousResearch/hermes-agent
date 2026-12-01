---
name: shodan-conta
description: Ver créditos, plano, tendências e limites da conta Shodan.
version: 1.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, conta, creditos, trends, enterprise]
    related_skills: [shodan]
---

# Shodan Conta Skill

Mostra plano, créditos restantes e limites da chave, o IP de saída do TARS, séries históricas (Trends) e
explica as ferramentas que dependem de plano Enterprise.

## When to Use

"Quantos créditos Shodan restam", "qual meu plano", "qual IP o TARS usa para sair", "evolução mensal de
servidores nginx", ou quando uma ferramenta responder 401/403.

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` → `tool_describe` → `tool_call` (`mcp__shodan__*`).

## Quick Reference

- `shodan_api_info`: `plan`, `query_credits`, `scan_credits`, `monitored_ips`, `usage_limits`.
- `shodan_account_profile`: membro, data de criação.
- `shodan_my_ip`: IP público de saída do TARS. `shodan_http_headers`: cabeçalhos que o cliente envia.
- `shodan_trends_search`: `query`, `facets` → contagem mês a mês desde 2017. `shodan_trends_filters`, `shodan_trends_facets`.
- Só Enterprise (respondem 401/403 no plano atual, testado em 2026-12-01): `shodan_scan_internet`, `shodan_datasets`,
  `shodan_dataset_files`, `shodan_org_info`, `shodan_org_member_add`, `shodan_org_member_remove`.

## Procedure

1. Antes de tarefas que gastam crédito, consulte `shodan_api_info` e diga o saldo.
2. Em erro 401/403, explique que o recurso exige outro plano, sem tentar de novo.
3. Em 503 ("unavailable at the moment"), é instabilidade do Shodan: tente mais tarde.
4. Para tendências, `shodan_trends_search` com facets curtos (`country:5`).

## Pitfalls

- Créditos renovam no início do mês; não há como comprar mais pelo TARS.
- A chave nunca aparece nas respostas; não tente lê-la de arquivos.

## Verification

`shodan_api_info` devolve `plan: dev` e os créditos atuais.
