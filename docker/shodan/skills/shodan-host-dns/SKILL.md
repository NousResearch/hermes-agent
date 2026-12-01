---
name: shodan-host-dns
description: Investigar IP, rede, domínio, DNS e certificados no Shodan.
version: 2.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, ip, dns, ssl, recon]
    related_skills: [shodan, shodan-vulnerabilidades]
---

# Shodan Host e DNS Skill

Perfil de exposição de um IP, de uma rede ou de um domínio com os dados já coletados pelo Shodan, sem
tocar no alvo. Para varredura ativa, use shodan-scan.

## When to Use

"O que está exposto no IP X", "portas abertas do meu servidor", "subdomínios de exemplo.com.br",
"quem responde por este IP", "certificados deste domínio", "o que existe na rede 200.x.x.0/24".

## Prerequisites

MCP `shodan` ativo. `mcp__shodan__host` e `mcp__shodan__domain` são chamadas direto; as demais via `tool_call`.

## Quick Reference

- `host`: `ip`. Portas, serviços com versão, org, ASN, país, hostnames, vulns, data da coleta. Grátis.
  `raw=true` devolve os banners completos; `history=true` pede banners antigos (no plano dev cai para os atuais, com aviso).
- `domain`: `domain`, `type` (A, AAAA, CNAME, NS, SOA, MX, TXT), `history`, `page`. Subdomínios e registros. 1 credit.
- `ssl`: `domain`, `limit`. Certificados vistos (CN, emissor, validade, IP, porta). 1 credit.
- `dns_resolve`: `hostnames` (vírgula). `dns_reverse`: `ips`. Grátis.
- Rede: `search` com `net:200.10.0.0/24` (só índice, não escaneia).

## Procedure

1. Domínio → `dns_resolve` para os IPs; superfície completa → `domain`.
2. IP → `host`.
3. Rede → `search` com `net:` e `limit` baixo; explique que é dado indexado, não scan ao vivo.
4. Relate portas e serviços com versão, data da coleta, vulns indicadas e recomendações defensivas.

## Pitfalls

- IP sem dados retorna "não tem dados indexados": não prova que nada está aberto.
- CDNs (Cloudflare, Akamai) mostram a borda, não o servidor real.
- `vulns` são inferidas pela versão do banner; confirme antes de afirmar.

## Verification

`host` de `8.8.8.8` → Google LLC, portas 53 e 443; `dns_reverse` de `8.8.8.8` → `dns.google`.
