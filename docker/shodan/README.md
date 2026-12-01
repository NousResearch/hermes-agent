# tars-shodan

MCP do Shodan para o TARS. A imagem upstream (`mcp/cyreslab-ai-shodan`, MIT, fixada por digest) só fala
stdio e traz 5 ferramentas (`get_host_info`, `search_shodan`, `scan_network_range`, `get_ssl_info`,
`search_iot_devices`). `http-bridge.mjs` expõe o servidor em `http://shodan:8062/mcp` e soma as 53
ferramentas de `shodan-tools.mjs`, uma por endpoint documentado:

- REST `api.shodan.io` (developer.shodan.io/api e openapi.json): busca, contagem, tokens, filtros, facets,
  host com histórico, portas, protocolos, scans, alertas, gatilhos, notificadores, buscas salvas, DNS,
  utilitários, conta, dados em massa e organização.
- Trends `trends.shodan.io/api/v1`.
- CVEDB `cvedb.shodan.io` (a Exploits API `exploits.shodan.io` responde 301 para ela; verificado em 2026-12-01).

Stream API (`stream.shodan.io`) não virou ferramenta: é um fluxo contínuo e exige plano Enterprise.

## Chave e config

- `${TARS_CONFIG_DIR}/shodan.env` (em `/srv/tars/config`, modo 600): `SHODAN_API_KEY=...`. Nunca no git.
- `config.yaml` do Hermes (`/srv/tars/hermes/config.yaml`), em `mcp_servers`:
  `shodan: {url: http://shodan:8062/mcp, enabled: true, protocol: legacy, timeout: 90, connect_timeout: 30}`.

## Skills

`skills/` tem o pacote (`shodan` + 6 skills por tarefa). Instalação no runtime:

```powershell
wsl -d tars -u root -e sh -c "mkdir -p /srv/tars/hermes/skills/security && cp -r /mnt/d/TARS/hermes-agent/docker/shodan/skills/. /srv/tars/hermes/skills/security/ && chown -R 10000:10000 /srv/tars/hermes/skills/security"
```

## Estado testado (2026-12-01, plano `dev`)

Funcionam: as 5 upstream, busca/contagem/tokens/filtros/facets, host com histórico, portas, protocolos,
scans (lista e status; pedido recusa IP privado e exige `authorized=true`), ciclo completo de alertas,
gatilhos e notificadores, buscas salvas, DNS, conta, utilitários, Trends e CVEDB.
Dependem do Shodan: `shodan_saved_queries_search` e `_tags` respondiam 503 "unavailable at the moment".
Exigem Enterprise (403/401 no plano dev): `shodan_scan_internet`, `shodan_datasets`, `shodan_dataset_files`, `shodan_org_*`.
