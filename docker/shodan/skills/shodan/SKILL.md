---
name: shodan
description: Mapa das ferramentas Shodan do TARS e qual skill usar.
version: 2.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, osint, recon, seguranca]
    related_skills: [shodan-busca, shodan-host-dns, shodan-vulnerabilidades, shodan-monitoramento, shodan-scan, shodan-conta]
---

# Shodan Skill

Ponto de entrada do pacote Shodan do TARS: diz qual ferramenta do MCP `shodan` resolve cada pedido e qual
skill detalha o uso. Não faz consultas sozinha.

## When to Use

Exposição de serviços na Internet, IPs, domínios, certificados, dispositivos IoT, CVEs, monitoramento de
redes próprias ou créditos da conta Shodan.

## Prerequisites

- MCP `shodan` ativo (`http://shodan:8062/mcp`, container `tars-shodan`).
- Nomes completos: `mcp__shodan__<nome>`. As 5 do núcleo ficam sempre visíveis e se chamam direto:
  `mcp__shodan__count`, `mcp__shodan__search`, `mcp__shodan__host`, `mcp__shodan__domain`, `mcp__shodan__cve`.
- As demais ficam sob demanda: `tool_search` com `queries: ["shodan alert"]`, depois `tool_call` com o nome exato.
- Plano da chave: `dev` (100 query credits e 100 scan credits por mês, 16 IPs monitorados). Saldo: `account_plan`.

## Quick Reference

| Pedido | Ferramenta | Custo | Skill |
|---|---|---|---|
| Quantos / ranking (país, org, porta, produto) | `count` | grátis | shodan-busca |
| Listar hosts de uma busca, rede (`net:`) ou IoT | `search` | 1 query credit com filtro | shodan-busca |
| Tudo sobre um IP | `host` | grátis | shodan-host-dns |
| Subdomínios e DNS de um domínio | `domain` | 1 query credit | shodan-host-dns |
| Uma CVE (CVSS, EPSS, KEV) | `cve` | grátis | shodan-vulnerabilidades |
| Certificados de um domínio | `ssl` | 1 query credit | shodan-host-dns |
| Resolver / reverso | `dns_resolve`, `dns_reverse` | grátis | shodan-host-dns |
| Sintaxe da busca | `query_parse`, `query_filters`, `query_facets` | grátis | shodan-busca |
| Buscas da comunidade | `saved_queries`, `saved_queries_search`, `saved_queries_tags` | grátis | shodan-busca |
| CVEs de produto, CPEs, GHSA, EUVD | `cve_list`, `cpe_list`, `ghsa`, `euvd` | grátis | shodan-vulnerabilidades |
| Monitorar rede própria | `alert_*`, `notifier_*` | grátis (limite de IPs) | shodan-monitoramento |
| Scan sob demanda | `scan_request`, `scan_status`, `scan_list`, `ports`, `protocols` | 1 scan credit por IP | shodan-scan |
| Créditos, plano, IP de saída | `account_plan`, `account_profile`, `my_ip`, `http_headers` | grátis | shodan-conta |
| Série mensal | `trends_search`, `trends_filters`, `trends_facets` | grátis | shodan-conta |
| Enterprise (403 no plano dev) | `scan_internet`, `data_datasets`, `data_files`, `org_*` | — | shodan-conta |

## Procedure

1. Pergunta de quantidade ou ranking → `count` (grátis). Precisa de exemplos → `search` com `limit` 5.
2. Um IP → `host`. Um domínio → `domain` ou `dns_resolve`. Uma CVE → `cve`.
3. Outros pedidos: classifique pela tabela e carregue a skill indicada.
4. Avise quando gastar crédito. Ações que alteram a conta ou tocam alvos (scan, alertas, notificadores) pedem aprovação.

## Pitfalls

- Busca usa filtros separados por espaço: `product:nginx country:BR port:443`. Sem AND/OR nem parênteses
  (plano dev); alternativas com vírgula dentro do filtro: `port:22,2222`, `country:BR,AR`.
- `country:` usa código ISO (BR, US). `site:` não existe: use `hostname:`. As ferramentas corrigem esses
  casos sozinhas e avisam em `notes`.
- Não use `scan_request` para responder perguntas: ele toca o alvo. `search` e `host` só leem o índice.

## Verification

`count` com `product:OpenSSH country:BR` devolve `total` acima de 100 mil.
