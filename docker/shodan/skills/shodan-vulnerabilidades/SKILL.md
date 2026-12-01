---
name: shodan-vulnerabilidades
description: Consultar CVEs, KEV, EPSS e CPEs na CVEDB do Shodan.
version: 2.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, cve, kev, epss, cpe, vulnerabilidade]
    related_skills: [shodan, shodan-busca, shodan-host-dns]
---

# Shodan Vulnerabilidades Skill

Consulta a CVEDB do Shodan (cvedb.shodan.io): detalhes de CVE, presença no KEV da CISA, probabilidade de
exploração (EPSS), CPEs e avisos GHSA/EUVD. Grátis, não gasta créditos.

## When to Use

"Essa CVE é explorada?", "CVEs do nginx que estão no KEV", "qual o CPE do OpenSSH 8.9",
"prioriza estas vulnerabilidades", ou explicar o campo `vulns` de `host`.

## Prerequisites

MCP `shodan` ativo. `mcp__shodan__cve` é chamada direto; as demais via `tool_call`.

## Quick Reference

- `cve`: `cve_id`. Resumo, CVSS, EPSS, `kev`, `ransomware_campaign`, CPEs (15), referências (8), data.
- `cve_list`: `product` ou `cpe23`, `is_kev`, `sort_by_epss`, `start_date`/`end_date` (AAAA-MM-DD), `limit` (padrão 10), `skip`, `count`.
- `cpe_list`: `product`, `limit` (padrão 20). Use o CPE exato em `cve_list`.
- `ghsa`: `ghsa_id`. `euvd`: `euvd_id`.

## Procedure

1. Uma CVE → `cve`; destaque CVSS, EPSS e se está no KEV.
2. Produto → `cpe_list` para achar a versão → `cve_list` com `cpe23` e `sort_by_epss=true`.
3. Priorize: KEV primeiro, depois EPSS, depois CVSS.
4. Exposição na Internet → `count` (facet `vuln` exige plano acadêmico ou superior).

## Pitfalls

- A CVEDB é lenta em listas: `cve_list` só com `product` pode dar 524 após 2 minutos (inclusive com `is_kev`,
  testado em 2026-12-01). Prefira `cpe23` exato e `limit` pequeno; se der 524, diga que a CVEDB está lenta.
- EPSS é probabilidade, não certeza; KEV indica exploração observada.
- Backports (Debian/Ubuntu/RHEL) corrigem sem mudar a versão: não afirme vulnerável só pela versão.
- Não gere nem procure código de exploit.

## Verification

`cve` com `CVE-2021-44228` devolve o resumo do Log4Shell e `kev: true`.
