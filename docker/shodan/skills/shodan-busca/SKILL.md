---
name: shodan-busca
description: Buscar e contar serviços expostos no Shodan gastando pouco crédito.
version: 2.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, busca, osint, iot]
    related_skills: [shodan, shodan-host-dns, shodan-vulnerabilidades]
---

# Shodan Busca Skill

Conta e lista serviços no índice do Shodan (produtos, portas, países, organizações, redes, IoT). Não
consulta um IP específico (use shodan-host-dns) nem dispara scans.

## When to Use

"Quantos servidores X existem no Brasil", "quais organizações expõem a porta 5432", "câmeras em SP",
"top produtos na porta 443", "o que existe na rede 200.x.x.0/24", ou validar a sintaxe de uma busca.

## Prerequisites

MCP `shodan` ativo. `mcp__shodan__count` e `mcp__shodan__search` são chamadas direto; as demais via `tool_call`.

## Quick Reference

- `count` (grátis): `query`, `facets` (`country:10,org:5,port,product`). Total e ranking.
- `search`: `query`, `limit` (padrão 10), `page`, `facets`. Devolve `total` e hosts resumidos (IP, porta, org,
  produto, versão, país, título HTTP, vulns). 1 query credit com filtro ou página > 1.
- Rede: `search` com `net:200.10.0.0/24`. IoT: `search` com `webcam country:BR`, `device:router`, `product:"Hikvision"`.
- `query_parse`: confere a busca (filtros reconhecidos) sem custo. `query_filters`, `query_facets`: listas oficiais.
- `saved_queries` (`sort=votes`), `saved_queries_search`, `saved_queries_tags`: ideias da comunidade.

Filtros úteis: `country:BR`, `city:"Sao Paulo"`, `org:"Nome"`, `asn:AS28573`, `net:200.0.0.0/16`, `port:22`,
`product:nginx`, `version:1.18`, `http.title:"login"`, `ssl.cert.subject.cn:exemplo.com`, `hostname:exemplo.com`,
`has_screenshot:true`, `vuln:CVE-2021-44228` (vuln exige plano acadêmico ou superior).

## Procedure

1. "Quantos" ou "quais os principais" → só `count` com facets.
2. Precisa de exemplos → `search` com `limit` 5.
3. Lista longa → `search` com `page`, uma página por vez, avisando o custo.
4. Resuma: total, ranking, 3 a 5 exemplos com IP, porta, org e data da coleta.

## Pitfalls

- Sem AND/OR/parênteses no plano dev: espaço já combina filtros; para alternativas use vírgula (`port:80,443`).
  A ferramenta remove AND, converte `country:Brasil` em `country:BR` e `site:` em `hostname:`, e explica em `notes`.
- `saved_queries_search` e `_tags` às vezes respondem 503 do lado do Shodan; use `saved_queries`.
- Não liste IPs vulneráveis de terceiros para fins de invasão; foque em estatística e defesa.

## Verification

`count` com `product:nginx` e `facets=country:3` devolve três países com contagem.
