---
name: shodan-conta
description: Ver créditos, plano, tendências e limites da conta Shodan.
version: 2.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, conta, creditos, trends, enterprise]
    related_skills: [shodan]
---

# Shodan Conta Skill

Mostra plano, créditos e limites da chave, o IP de saída do TARS, séries históricas (Trends) e explica
as ferramentas que dependem de plano Enterprise.

## When to Use

"Quantos créditos Shodan restam", "qual meu plano", "qual IP o TARS usa para sair", "evolução mensal de
servidores nginx", ou quando uma ferramenta responder 401/403.

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` (`queries: ["shodan account"]`) e `tool_call`.

## Quick Reference

- `account_plan`: `plan`, `query_credits`, `scan_credits`, `monitored_ips`, `usage_limits`.
- `account_profile`: membro, data de criação.
- `my_ip`: IP público de saída do TARS. `http_headers`: cabeçalhos que o cliente envia.
- `trends_search`: `query`, `facets` → contagem mês a mês desde 2017. `trends_filters`, `trends_facets`.
- Só Enterprise (403 no plano dev, testado em 2026-12-01): `scan_internet`, `data_datasets`, `data_files`,
  `org_info`, `org_member_add`, `org_member_remove`.

## Procedure

1. Antes de tarefas que gastam crédito, consulte `account_plan` e diga o saldo.
2. Em 401/403, explique que o recurso exige outro plano, sem tentar de novo.
3. Em 503 ("unavailable at the moment"), é instabilidade do Shodan: tente mais tarde.
4. Tendências: `trends_search` com facets curtos (`country:5`).

## Pitfalls

- Créditos renovam no início do mês; não há como comprar mais pelo TARS.
- A chave nunca aparece nas respostas; não tente lê-la de arquivos.

## Verification

`account_plan` devolve `plan: dev` e os créditos atuais.
