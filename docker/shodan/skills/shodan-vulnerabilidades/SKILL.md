---
name: shodan-vulnerabilidades
description: Consultar CVEs, KEV, EPSS e CPEs na CVEDB do Shodan.
version: 1.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, cve, kev, epss, cpe, vulnerabilidade]
    related_skills: [shodan, shodan-busca, shodan-host-dns]
---

# Shodan Vulnerabilidades Skill

Consulta a CVEDB oficial do Shodan (cvedb.shodan.io): detalhes de CVE, presença no catálogo KEV da CISA,
probabilidade de exploração (EPSS), CPEs e avisos GHSA/EUVD. Gratuita, não gasta créditos. A antiga
Exploits API do Shodan foi descontinuada e redireciona para a CVEDB.

## When to Use

"Essa CVE é explorada?", "CVEs do nginx que estão no KEV", "qual o CPE do OpenSSH 8.9",
"prioriza estas vulnerabilidades", ou complementar o campo `vulns` de `get_host_info`.

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` → `tool_describe` → `tool_call` (`mcp__shodan__*`).

## Quick Reference

- `shodan_cve`: `cve_id`. Resumo, CVSS v2/v3, EPSS, `kev`, `ransomware_campaign`, CPEs, referências, datas.
- `shodan_cves`: `product` ou `cpe23`, `is_kev`, `sort_by_epss`, `start_date`/`end_date` (AAAA-MM-DD), `limit`, `skip`, `count`.
- `shodan_cpes`: `product`, `limit`, `skip`, `count`. Use o CPE exato em `shodan_cves`.
- `shodan_ghsa`: `ghsa_id`. `shodan_euvd`: `euvd_id`.

## Procedure

1. Uma CVE → `shodan_cve`; destaque CVSS, EPSS (percentil) e se está no KEV.
2. Produto → `shodan_cpes` para achar a versão → `shodan_cves` com `cpe23` e `sort_by_epss=true`, `limit` 10.
3. Para priorizar, ordene por KEV primeiro, depois EPSS, depois CVSS.
4. Para medir exposição na Internet, combine com `shodan_host_count` (facet `vuln` exige plano acadêmico ou superior).

## Pitfalls

- EPSS é probabilidade, não certeza; KEV indica exploração observada.
- Versões em banners podem ter backport de correção (Debian/Ubuntu/RHEL); não afirme vulnerável só pela versão.
- Não gere nem procure código de exploit; o foco é avaliação e correção.
- A CVEDB é lenta em listas sem filtro (`/cves` só com `product` chegou a 524 após 2 min); prefira `is_kev=true` ou `sort_by_epss=true` com `limit` pequeno.

## Verification

`shodan_cve` com `CVE-2021-44228` devolve o resumo do Log4Shell e `kev: true`.
