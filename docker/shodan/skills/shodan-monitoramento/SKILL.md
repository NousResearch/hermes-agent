---
name: shodan-monitoramento
description: Monitorar redes próprias com alertas do Shodan.
version: 2.0.0
author: Thierry Braga, Hermes Agent
license: MIT
metadata:
  hermes:
    category: security
    tags: [shodan, alertas, monitor, notificacao]
    related_skills: [shodan, shodan-scan]
---

# Shodan Monitoramento Skill

Cria e administra alertas do Shodan Monitor sobre IPs e redes do usuário, com gatilhos (novo serviço,
banco aberto, vulnerável, malware...) e notificadores (e-mail, Slack, Telegram, webhook...). Só para
ativos do próprio usuário ou da organização que ele representa.

## When to Use

"Me avise se abrir porta nova no meu servidor", "monitore a rede da empresa", "liste meus alertas",
"pare de avisar sobre a porta 22", "mande os alertas para o Slack".

## Prerequisites

MCP `shodan` ativo; ferramentas via `tool_search` (`queries: ["shodan alert"]`) e `tool_call` (`mcp__shodan__alert_*`).
Limite do plano dev: 16 IPs monitorados (`monitored_ips` em `account_plan`).

## Quick Reference

Alertas:
- `alert_create`: `name`, `ips` (IPs/CIDRs com vírgula), `expires` (segundos, opcional) → `id`.
- `alert_list`, `alert_info` (`id`), `alert_edit` (`id`, `ips`), `alert_delete` (`id`).
- `alert_triggers`: gatilhos (`any`, `new_service`, `open_database`, `vulnerable`, `malware`, `industrial_control_system`...).
- `alert_trigger_on` / `alert_trigger_off`: `id`, `trigger` (vírgula).
- `alert_ignore` / `alert_unignore`: `id`, `trigger`, `service` (`ip:porta`).
- `alert_notifier_add` / `alert_notifier_remove`: `id`, `notifier_id` (`default` é o e-mail da conta).

Notificadores:
- `notifier_providers`: campos por provedor (email: `to`; webhook: `url`; slack: `webhook_url`...).
- `notifier_list`, `notifier_get` (`id`).
- `notifier_create`: `provider`, `description`, `args` (objeto com os campos) → `id`.
- `notifier_update`: `id`, `args`. `notifier_delete`: `id`.

## Procedure

1. Confirme que os IPs/redes são do usuário e o limite de IPs.
2. `alert_create` → `alert_trigger_on` (sugestão: `new_service,vulnerable,open_database,malware`).
3. Notificação: `default` ou `notifier_create`, ligado com `alert_notifier_add`.
4. Ruído conhecido → `alert_ignore`.
5. Mostre o `id` do alerta e o que dispara.

## Pitfalls

- Alertas e notificadores ficam na conta Shodan até apagar; confirme antes de criar ou apagar.
- Todas as ferramentas que criam, mudam ou apagam pedem aprovação do usuário no TARS.
- Criar notificador de e-mail pode enviar e-mail de verificação ao destinatário.
- Ligar notificador antes dos gatilhos falha ("Triggers need to be enabled first").

## Verification

Depois de criar, `alert_info` mostra os IPs e os `triggers` ligados; `alert_list` inclui o alerta.
