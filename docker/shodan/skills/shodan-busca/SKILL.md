---
name: shodan-busca
description: Buscar serviços expostos no Shodan gastando pouco crédito.
version: 1.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, busca, osint, iot]
    related_skills: [shodan, shodan-host-dns, shodan-vulnerabilidades]
---

# Shodan Busca Skill

Monta buscas no índice do Shodan (serviços, produtos, portas, países, organizações, IoT) e lê estatísticas
por facets. Não consulta um IP específico (use shodan-host-dns) nem dispara scans.

## When to Use

"Quantos servidores X existem no Brasil", "quais organizações expõem porta 5432", "câmeras abertas em SP",
"top produtos na porta 443", ou validar a sintaxe de uma busca.

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` → `tool_describe` → `tool_call` (`mcp__shodan__*`).

## Quick Reference

- `shodan_host_count` (grátis): `query`, `facets` (`country:10,org:5,port,product,vuln`). Responde totais e distribuição sem gastar crédito.
- `search_shodan`: `query`, `facets` (lista), `max_items`, `fields`, `summarize=true` para resumo. 1 credit se houver filtro.
- `shodan_host_search_page`: `query`, `page`, `fields` (ex.: `ip_str,port,org,http.title`), `facets`. 100 resultados por página; cada página > 1 custa 1 credit. Com `fields`, `minify` vira false sozinho.
- `search_iot_devices`: `device_type` (webcam, router, printer, smart tv...), `country` (BR).
- `shodan_search_tokens`: valida a busca (filtros reconhecidos, erros) sem custo.
- `shodan_search_filters` / `shodan_search_facets`: listas oficiais de filtros e facets.
- `shodan_saved_queries` (`sort=votes`), `shodan_saved_queries_search`, `shodan_saved_queries_tags`: ideias de buscas da comunidade.

Filtros úteis: `country:BR`, `city:"Sao Paulo"`, `org:"Nome"`, `asn:AS28573`, `net:200.0.0.0/16`, `port:22`,
`product:nginx`, `version:1.18`, `http.title:"login"`, `ssl.cert.subject.cn:exemplo.com`, `hostname:exemplo.com`,
`has_screenshot:true`, `vuln:CVE-2021-44228` (vuln exige plano acadêmico ou superior).

## Procedure

1. Valide a sintaxe com `shodan_search_tokens` se a busca tiver mais de dois filtros.
2. Para perguntas de "quantos" ou "quais os principais", use só `shodan_host_count` com facets.
3. Se precisar de exemplos de hosts, use `search_shodan` com `max_items` pequeno e `summarize=true`.
4. Precisando de lista longa, `shodan_host_search_page` com `fields` mínimos, uma página por vez, avisando o custo.
5. Resuma: total, distribuição, 3–5 exemplos com IP, porta, org e data da coleta.

## Pitfalls

- AND/OR e parênteses na busca exigem plano Corporate; no plano dev use filtros simples separados por espaço.
- `shodan_saved_queries_search` e `_tags` às vezes respondem 503 do lado do Shodan; tente `shodan_saved_queries`.
- Não liste IPs de dispositivos vulneráveis de terceiros para fins de invasão; foque em estatística e defesa.

## Verification

`shodan_host_count` com `product:nginx` e `facets=country:3` devolve três países com contagem.
