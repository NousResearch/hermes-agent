# tars-shodan

MCP do Shodan para o TARS em `http://shodan:8062/mcp`. `http-bridge.mjs` é um servidor MCP HTTP mínimo
(JSON-RPC em POST, sem SSE) e `shodan-tools.mjs` tem as 54 ferramentas, uma por endpoint documentado:

- REST `api.shodan.io` (developer.shodan.io/api e openapi.json), Trends `trends.shodan.io/api/v1` e
  CVEDB `cvedb.shodan.io` (a Exploits API `exploits.shodan.io` redireciona para ela).
- A imagem base continua sendo a do upstream (`mcp/cyreslab-ai-shodan`, MIT, fixada por digest) só pelo
  Node; o servidor stdio dela não roda mais. Os nomes antigos (`get_host_info`, `search_shodan`,
  `scan_network_range`, `get_ssl_info`, `search_iot_devices`, `shodan_*`) continuam aceitos como apelidos.

Stream API (`stream.shodan.io`) não virou ferramenta: é um fluxo contínuo e exige plano Enterprise.

## Nomes e visibilidade

Nomes curtos e agrupados por prefixo, porque o Hermes já soma `mcp__shodan__` (um modelo local pequeno
errava nomes longos como `shodan_host_count`). O núcleo fica sempre visível pelo
`tools.tool_search.keep_visible` do `config.yaml`; o resto fica atrás do `tool_search`.

| Grupo | Ferramentas |
|---|---|
| Núcleo (sempre visível) | `count`, `search`, `host`, `domain`, `cve` |
| Sintaxe | `query_parse`, `query_filters`, `query_facets` |
| Certificados e DNS | `ssl`, `dns_resolve`, `dns_reverse`, `ports`, `protocols` |
| Vulnerabilidades | `cve_list`, `cpe_list`, `ghsa`, `euvd` |
| Scans | `scan_request`, `scan_internet`, `scan_list`, `scan_status` |
| Alertas | `alert_list`, `alert_info`, `alert_triggers`, `alert_create`, `alert_edit`, `alert_delete`, `alert_trigger_on`, `alert_trigger_off`, `alert_ignore`, `alert_unignore`, `alert_notifier_add`, `alert_notifier_remove` |
| Notificadores | `notifier_list`, `notifier_providers`, `notifier_get`, `notifier_create`, `notifier_update`, `notifier_delete` |
| Comunidade | `saved_queries`, `saved_queries_search`, `saved_queries_tags` |
| Conta | `account_plan`, `account_profile`, `my_ip`, `http_headers` |
| Trends e Enterprise | `trends_search`, `trends_filters`, `trends_facets`, `data_datasets`, `data_files`, `org_info`, `org_member_add`, `org_member_remove` |

Só GET é leitura; as 16 restantes (scan, alertas, notificadores, membros) têm `readOnlyHint: false` e, com
`trust: untrusted`, pedem aprovação no Hermes.

`search` e `count` corrigem a busca antes de gastar crédito e explicam em `notes`: tiram `AND`, trocam
`, ` por espaço, `site:` por `hostname:` e `country:Brasil` por `country:BR`. `OR` e parênteses (que o
plano dev recusa) voltam um erro explicando como reescrever. Também aceitam `queries`/listas onde o
schema pede texto, que é o formato que modelos pequenos copiam do `tool_search`.

## Chave e config

- `${TARS_CONFIG_DIR}/shodan.env` (em `/srv/tars/config`, modo 600): `SHODAN_API_KEY=...`. Nunca no git.
- `config.yaml` do Hermes (`/srv/tars/hermes/config.yaml`), em `mcp_servers`:
  `shodan: {url: http://shodan:8062/mcp, enabled: true, protocol: legacy, timeout: 180, connect_timeout: 30, trust: untrusted}`.
- Em `tools.tool_search`: `keep_visible: [mcp__shodan__count, mcp__shodan__search, mcp__shodan__host, mcp__shodan__domain, mcp__shodan__cve]`.

## Skills

`skills/` tem o pacote (`shodan` + 6 skills por tarefa). Instalação no runtime:

```powershell
wsl -d tars -u root -e sh -c "mkdir -p /srv/tars/hermes/skills/security && cp -r /mnt/d/TARS/hermes-agent/docker/shodan/skills/. /srv/tars/hermes/skills/security/ && chown -R 10000:10000 /srv/tars/hermes/skills/security"
```

## Estado testado (2026-12-01, plano `dev`)

Testadas ao vivo pela ponte, 47 de 54: núcleo, sintaxe, SSL/DNS, portas e protocolos, `cpe_list`, `ghsa`,
scans (lista e status; pedido recusado sem `authorized=true`), ciclo completo de alertas (criar, editar,
gatilhos, ignorar, notificador, apagar), notificadores (leitura), buscas salvas, conta e Trends.
Não chamadas de propósito: `notifier_create/update/delete` (enviariam e-mail de verificação), `org_member_*` e `data_files` (Enterprise).
Dependem do Shodan: `saved_queries_search` e `_tags` respondiam 503; `cve_list` com `product` e `euvd`
deram 524 (CVEDB lenta). `host` com `history=true` responde 404 neste plano e a ferramenta cai para os dados atuais.
Exigem Enterprise (403): `scan_internet`, `data_datasets`, `data_files`, `org_*`.
