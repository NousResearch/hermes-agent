---
name: shodan-scan
description: Pedir scans Shodan sob demanda só em alvos autorizados.
version: 2.0.0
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
status. Toca o alvo: exige autorização e gasta 1 scan credit por IP.

## When to Use

O usuário quer dados atualizados de um ativo PRÓPRIO ou que ele está autorizado por escrito a testar
(contrato de pentest, escopo de bug bounty que permita, rede da empresa sob sua responsabilidade).
"Faça um scan com o Shodan" sem alvo próprio NÃO é isso: responda com `count`, `search` ou `host`, que só leem o índice.

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` (`queries: ["shodan scan"]`) e `tool_call`.
Créditos: `scan_credits` em `account_plan` (plano dev: 100 por mês).

## Regras legais (obrigatórias)

- Escanear sistemas de terceiros sem autorização pode ser crime (no Brasil, Lei 12.737/2012, art. 154-A do
  Código Penal, conforme o caso) e viola os termos do Shodan. Na dúvida, NÃO escaneie.
- Antes de chamar, pergunte: o alvo é seu? Se não, existe autorização por escrito e o escopo inclui estes IPs?
- Só então chame com `authorized=true`. A ferramenta recusa sem isso. Nunca preencha `authorized=true` por conta própria.
- IPs privados (10/8, 172.16/12, 192.168/16) não são aceitos pelo Shodan.

## Quick Reference

- `ports`, `protocols`: o que o Shodan sabe coletar.
- `scan_request`: `ips` (IPs/CIDRs com vírgula), `authorized=true` → `id`, `count`, `credits_left`.
- `scan_status`: `id` → `SUBMITTING`, `QUEUE`, `PROCESSING`, `DONE`.
- `scan_list`: scans da conta.
- `scan_internet`: Internet inteira numa porta; só Enterprise (403 no plano dev).

## Procedure

1. Confirme a autorização e informe o custo (IPs × 1 credit) e o saldo.
2. `scan_request` com `authorized=true` (pede aprovação no TARS); guarde o `id`.
3. Acompanhe com `scan_status` sem loop: avise o usuário e consulte depois.
4. Com `DONE`, leia o resultado com `host` de cada IP.

## Pitfalls

- Um /24 custa 256 credits: o plano dev não comporta; reduza o escopo.
- O resultado entra no índice do Shodan e fica visível para outros usuários do Shodan.

## Verification

`scan_list` mostra o scan e `scan_status` chega a `DONE`.
