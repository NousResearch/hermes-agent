---
name: shodan-monitoramento
description: Monitorar redes próprias com alertas do Shodan.
version: 1.0.0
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

MCP `shodan` ativo; ferramentas via `tool_search` → `tool_describe` → `tool_call` (`mcp__shodan__*`).
Limite do plano dev: 16 IPs monitorados (veja `monitored_ips` em `shodan_api_info`).

## Quick Reference

Alertas:
- `shodan_alert_create`: `name`, `ips` (IPs/CIDRs com vírgula), `expires` (segundos, opcional) → devolve `id`.
- `shodan_alerts_list`, `shodan_alert_info` (`id`), `shodan_alert_edit` (`id`, `ips`), `shodan_alert_delete` (`id`).
- `shodan_alert_triggers`: gatilhos disponíveis (`any`, `new_service`, `open_database`, `vulnerable`, `malware`, `industrial_control_system`...).
- `shodan_alert_trigger_enable` / `_disable`: `id`, `trigger` (vírgula).
- `shodan_alert_ignore_service` / `_unignore_service`: `id`, `trigger`, `service` (`ip:porta`).
- `shodan_alert_notifier_add` / `_remove`: `id`, `notifier_id` (`default` é o e-mail da conta).

Notificadores:
- `shodan_notifier_providers`: campos exigidos por provedor (email: `to`; webhook: `url`; slack, telegram...).
- `shodan_notifiers_list`, `shodan_notifier_get` (`id`).
- `shodan_notifier_create`: `provider`, `description`, `args` (objeto com os campos do provedor) → `id`.
- `shodan_notifier_update`: `id`, `args`. `shodan_notifier_delete`: `id`.

## Procedure

1. Confirme que os IPs/redes pertencem ao usuário (pergunte se não estiver claro) e o limite de IPs.
2. `shodan_alert_create` → `shodan_alert_trigger_enable` com gatilhos pedidos (padrão sugerido: `new_service,vulnerable,open_database,malware`).
3. Notificação: use `default` ou crie com `shodan_notifier_create` e ligue via `shodan_alert_notifier_add`.
4. Ruído conhecido → `shodan_alert_ignore_service`.
5. Mostre ao usuário o `id` do alerta e o que dispara.

## Pitfalls

- Alertas e notificadores ficam na conta Shodan: são persistentes até apagar. Confirme antes de criar ou apagar.
- Não monitore IPs de terceiros sem autorização.
- Criar notificador de e-mail pode enviar e-mail de verificação ao destinatário.
- Ligar um notificador a um alerta sem gatilhos falha ("Triggers need to be enabled first"): ligue os gatilhos antes.

## Verification

Depois de criar, `shodan_alert_info` mostra os IPs e `triggers` ligados; `shodan_alerts_list` inclui o alerta.
