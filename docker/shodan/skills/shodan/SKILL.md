---
name: shodan
description: Mapa das 58 ferramentas Shodan e qual skill usar.
version: 1.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, osint, recon, seguranca]
    related_skills: [shodan-busca, shodan-host-dns, shodan-vulnerabilidades, shodan-monitoramento, shodan-scan, shodan-conta]
---

# Shodan Skill

Ponto de entrada do pacote Shodan do TARS. Diz qual ferramenta do MCP `shodan` resolve cada pedido e qual
skill detalha o uso. Não faz consultas sozinha: só roteia.

## When to Use

Qualquer pedido sobre exposição de serviços na Internet, IPs, domínios, certificados, dispositivos IoT,
CVEs/exploração conhecida, monitoramento de redes próprias ou créditos da conta Shodan.

## Prerequisites

- Servidor MCP `shodan` ativo (`http://shodan:8062/mcp`, container `tars-shodan`), chave em `/srv/tars/config/shodan.env`.
- As ferramentas ficam sob demanda: descubra com `tool_search` (ex.: `shodan host`, `shodan cve`), leia o schema com `tool_describe` e chame com `tool_call`. Nomes completos: `mcp__shodan__<nome>`.
- Plano atual da chave: `dev` (100 query credits e 100 scan credits por mês, 16 IPs monitorados). Confira com `shodan_api_info`.

## Quick Reference

| Pedido | Ferramenta | Custo | Skill |
|---|---|---|---|
| Tudo sobre um IP | `get_host_info`, `shodan_host_history` | grátis | shodan-host-dns |
| Hosts de uma rede (dados já coletados) | `scan_network_range` | 1 query credit | shodan-host-dns |
| Certificados de um domínio | `get_ssl_info` | 1 query credit | shodan-host-dns |
| Subdomínios e DNS | `shodan_dns_domain` | 1 query credit | shodan-host-dns |
| Resolver/reverso | `shodan_dns_resolve`, `shodan_dns_reverse` | grátis | shodan-host-dns |
| Buscar serviços | `search_shodan`, `shodan_host_search_page` | 1 credit com filtro ou página > 1 | shodan-busca |
| Contar/estatística | `shodan_host_count` | grátis | shodan-busca |
| Dispositivos IoT | `search_iot_devices` | 1 query credit | shodan-busca |
| Sintaxe da busca | `shodan_search_tokens`, `shodan_search_filters`, `shodan_search_facets` | grátis | shodan-busca |
| Buscas da comunidade | `shodan_saved_queries`, `shodan_saved_queries_search`, `shodan_saved_queries_tags` | grátis | shodan-busca |
| CVE, KEV, EPSS, CPE | `shodan_cve`, `shodan_cves`, `shodan_cpes`, `shodan_euvd`, `shodan_ghsa` | grátis | shodan-vulnerabilidades |
| Monitorar rede própria | `shodan_alert_*`, `shodan_notifier_*` | grátis (limite de IPs) | shodan-monitoramento |
| Scan sob demanda | `shodan_scan_request`, `shodan_scan_status`, `shodan_scans_list` | 1 scan credit por IP | shodan-scan |
| Portas e protocolos | `shodan_ports`, `shodan_protocols` | grátis | shodan-scan |
| Créditos, plano, IP de saída | `shodan_api_info`, `shodan_account_profile`, `shodan_my_ip`, `shodan_http_headers` | grátis | shodan-conta |
| Histórico mensal | `shodan_trends_search`, `shodan_trends_filters`, `shodan_trends_facets` | grátis | shodan-conta |
| Enterprise (sem acesso no plano dev) | `shodan_scan_internet`, `shodan_datasets`, `shodan_dataset_files`, `shodan_org_*` | — | shodan-conta |

## Procedure

1. Classifique o pedido pela tabela e carregue a skill indicada.
2. Prefira a ferramenta grátis que responde (ex.: `shodan_host_count` antes de `search_shodan`).
3. Diga ao usuário quando uma chamada gastar crédito e quantos restam (`shodan_api_info`).
4. Em qualquer ação ativa (scan, alerta), confirme que o alvo é do usuário ou autorizado.

## Pitfalls

- Dados do Shodan são coletas passadas: informe a data (`timestamp`/`last_update`).
- Não trate exposição como vulnerabilidade confirmada sem evidência; diga "potencialmente".
- Nunca exponha a chave da API; ela não aparece em nenhuma resposta das ferramentas.

## Verification

`shodan_api_info` responde com o plano e os créditos; `get_host_info` de `8.8.8.8` devolve Google LLC.
