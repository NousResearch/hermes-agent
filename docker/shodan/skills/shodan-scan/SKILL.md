---
name: shodan-scan
description: Pedir scans Shodan sob demanda só em alvos autorizados.
version: 1.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, scan, autorizacao, credito]
    related_skills: [shodan, shodan-host-dns, shodan-monitoramento]
---

# Shodan Scan Skill

Pede ao Shodan que reescaneie IPs/redes agora (scan ativo feito pelos coletores do Shodan) e acompanha o
status. É uma ação que toca o alvo: exige autorização e gasta 1 scan credit por IP.

## When to Use

O usuário quer dados atualizados de um ativo PRÓPRIO ou que ele está autorizado por escrito a testar
(contrato de pentest, escopo de bug bounty que permita, rede da empresa sob sua responsabilidade).

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` → `tool_describe` → `tool_call` (`mcp__shodan__*`).
Créditos: `scan_credits` em `shodan_api_info` (plano dev: 100 por mês).

## Regras legais (obrigatórias)

- Escanear sistemas de terceiros sem autorização pode ser crime (no Brasil, Lei 12.737/2012, art. 154-A do
  Código Penal, conforme o caso) e viola os termos do Shodan. Na dúvida, NÃO escaneie.
- Antes de chamar, pergunte e registre: o alvo é seu? Se não, existe autorização por escrito e o escopo inclui estes IPs?
- Só então chame com `authorized=true`. A ferramenta recusa sem isso. Nunca preencha `authorized=true` por conta própria.
- IPs privados (10/8, 172.16/12, 192.168/16) não são aceitos pelo Shodan.
- Para ver dados sem tocar no alvo, prefira `get_host_info` ou `scan_network_range` (só índice).

## Quick Reference

- `shodan_ports`, `shodan_protocols`: o que o Shodan sabe coletar.
- `shodan_scan_request`: `ips` (IPs/CIDRs com vírgula), `authorized=true` → `id`, `count`, `credits_left`.
- `shodan_scan_status`: `id` → `SUBMITTING`, `QUEUE`, `PROCESSING`, `DONE`.
- `shodan_scans_list`: scans da conta.
- `shodan_scan_internet`: scan da Internet inteira numa porta. Só com licença Enterprise liberada pelo Shodan; no plano atual responde 401.

## Procedure

1. Confirme a autorização (regras acima) e informe o custo (IPs × 1 credit) e o saldo.
2. `shodan_scan_request` com `authorized=true`; guarde o `id`.
3. Acompanhe com `shodan_scan_status` (minutos a horas); não fique em loop: avise o usuário e consulte depois.
4. Com `DONE`, leia o resultado com `get_host_info` de cada IP.

## Pitfalls

- Um /24 custa 256 credits: o plano dev não comporta; reduza o escopo.
- O resultado entra no índice do Shodan e fica público para outros usuários do Shodan.

## Verification

`shodan_scans_list` mostra o scan e `shodan_scan_status` chega a `DONE`.
