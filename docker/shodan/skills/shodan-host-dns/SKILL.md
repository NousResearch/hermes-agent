---
name: shodan-host-dns
description: Investigar IP, rede, domínio, DNS e certificados no Shodan.
version: 1.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, ip, dns, ssl, recon]
    related_skills: [shodan, shodan-vulnerabilidades]
---

# Shodan Host e DNS Skill

Perfil de exposição de um IP, de uma rede CIDR ou de um domínio com os dados já coletados pelo Shodan
(sem tocar no alvo). Para varredura ativa, use shodan-scan.

## When to Use

"O que está exposto no IP X", "portas abertas do meu servidor", "subdomínios de exemplo.com.br",
"quem responde por este IP", "certificados deste domínio", "o que existe na rede 200.x.x.0/24".

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` → `tool_describe` → `tool_call` (`mcp__shodan__*`).

## Quick Reference

- `get_host_info`: `ip`, `max_items`, `fields`. Portas, serviços, org, ASN, localização, vulns, tags. Grátis.
- `shodan_host_history`: `ip`, `history=true` (banners antigos) ou `minify=true` (só portas e dados gerais).
- `scan_network_range`: `cidr` (ex.: `200.10.0.0/24`), `max_items`. Busca `net:` no índice; NÃO escaneia. 1 credit.
- `get_ssl_info`: `domain`. Certificados vistos para o domínio (CN, emissor, validade, IP). 1 credit.
- `shodan_dns_domain`: `domain`, `type` (A, AAAA, CNAME, NS, SOA, MX, TXT), `history`, `page`. Subdomínios e registros. 1 credit.
- `shodan_dns_resolve`: `hostnames` (lista com vírgula). `shodan_dns_reverse`: `ips`. Grátis.

## Procedure

1. Domínio → `shodan_dns_resolve` para os IPs; se o usuário quer superfície completa, `shodan_dns_domain`.
2. IP → `get_host_info` (campos curtos primeiro: `ip_str,ports,org,isp,location.country_name,vulns`).
3. Se pedir evolução, `shodan_host_history` com `history=true`.
4. Rede → `scan_network_range` com `max_items` baixo; explique que é dado indexado, não scan ao vivo.
5. Relate: portas/serviços com versão, data da última coleta, vulns indicadas e recomendações defensivas.

## Pitfalls

- IP sem dados retorna "No information available": não é prova de que nada está aberto.
- CDNs (Cloudflare, Akamai) mostram a borda, não o servidor real.
- `vulns` são inferidas por versão do banner; confirme antes de afirmar.
- `history=true` respondeu 404 para todos os IPs no plano dev (testado em 2026-12-01): o histórico não está disponível nesta chave; use `minify` ou `get_host_info`.

## Verification

`get_host_info` de `8.8.8.8` → Google LLC, portas 53 e 443; `shodan_dns_reverse` de `8.8.8.8` → `dns.google`.
