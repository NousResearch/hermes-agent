---
sidebar_position: 18
title: "Single-Port Ingress (API + Webapp)"
description: "Serve the Hermes API server and the Webapp behind one hostname/port with the built-in single_port router"
---

# Single-Port Ingress (API + Webapp)

A default Hermes gateway exposes two HTTP listeners:

| Surface | Default | Clients |
| --- | --- | --- |
| API server | `127.0.0.1:8642` | OpenAI-compatible `/v1/*`, native API clients, mobile app |
| Webapp / dashboard | `127.0.0.1:9120` | browser UI, WebSocket, dashboard routes |

Most reverse proxies and tunnels (Nginx, Caddy, Cloudflare Tunnel, Tailscale Funnel) expose one
hostname per upstream. If you want **one** public URL for both the app and the web UI, run the
built-in ingress router on a third loopback port and point the proxy at it:

```bash
python -m hermes_cli.single_port \
  --listen 127.0.0.1:9125 \
  --api 127.0.0.1:8642 \
  --web 127.0.0.1:9120
```

Then proxy `https://hermes.example.com` to `http://127.0.0.1:9125`.

## Routing

The router reads the first HTTP request line and the credential headers, picks an upstream, then
forwards bytes unchanged (WebSocket upgrades and streaming responses work):

| Request | Upstream |
| --- | --- |
| `/health`, `/v1/*` | API server |
| `/api/sessions`, `/api/jobs`, `/api/cron/*`, `/api/model/*`, `/api/platforms` with `Authorization: Bearer …` or `X-Api-Key` | API server |
| everything else, including browser `/api/sessions` with cookies | Webapp |

`/api/sessions` exists on both surfaces. Splitting by credential is what keeps the browser UI from
receiving 401s while native clients still reach the API.

## Security

- Keep `--listen` on loopback (`127.0.0.1`) and terminate TLS at the reverse proxy.
- The router adds no authentication; both upstreams keep their own auth (API key for the API server,
  dashboard sign-in for the Webapp).
- Do not expose the API server or Webapp directly to the internet without their own credentials.

## Run it as a service

A systemd unit (adjust paths and user):

```ini
[Unit]
Description=Hermes single-port ingress
After=network-online.target hermes-gateway.service

[Service]
ExecStart=/usr/bin/python3 -m hermes_cli.single_port --listen 127.0.0.1:9125
Restart=on-failure
User=hermes
WorkingDirectory=/opt/hermes

[Install]
WantedBy=multi-user.target
```

If you prefer an external router, the module is stdlib-only and can be vendored; the routing table
above is the part to keep stable.
