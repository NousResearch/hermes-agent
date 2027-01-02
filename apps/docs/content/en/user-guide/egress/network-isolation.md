---
title: "Network Egress Isolation (Docker)"
description: "Segment Docker networks so the agent sandbox can only reach allowlisted hosts"
---

# Network Egress Isolation for Docker Deployments

When running Hermes inside Docker, the default `network_mode: host` gives the
agent process unrestricted outbound network access. This guide shows how to
segment traffic so the agent core can only reach the services it needs, while
blocking arbitrary outbound connections.

This is primarily a defense against prompt injection attacks that attempt to
exfiltrate data via `curl`, `wget`, or raw HTTP from tool-generated shell
commands.

## Threat Model

The Hermes [SECURITY.md](https://github.com/NousResearch/hermes-agent/blob/main/SECURITY.md) §2 defines the trust model. The
terminal backend is the primary execution boundary. However, when running with
`network_mode: host`, any command the agent executes can reach any endpoint on
the network, including external ones.

Network egress isolation adds a second layer: even if a malicious command
executes inside the container, it cannot reach endpoints outside the
explicitly allowlisted set.

## Architecture

```
┌────────────────────────────────────────────────┐
│  Docker network: internal (no way out)         │
│                                                │
│   ┌─────────┐    ┌─────────┐    ┌──────────┐   │
│   │ ingress │───►│ gateway │───►│ egress-  │   │
│   │         │    │         │    │ proxy    │   │
│   └────▲────┘    └─────────┘    └────┬─────┘   │
└────────┼─────────────────────────────┼─────────┘
         │   Docker network: edge      │
         │                             ▼
  127.0.0.1:9120 on              allowlisted
  the Docker host                hosts only
```

Two Docker networks:

- **`internal`** has no route to the internet, the Docker host or your LAN. The gateway runs here
  and is attached to nothing else. Its `isolated` gateway mode matters: without it, containers on an
  internal network can still reach host services through the bridge address.
- **`edge`** is an ordinary bridge network. Only the two proxies are attached to it, alongside
  `internal`.

The gateway needs both proxies because it can't cross that boundary itself:

- **`ingress`** publishes the [Webapp](../docker.md#running-the-webapp) port, which Hermes Desktop,
  Hermes Mobile and browsers connect to. Docker doesn't publish ports for a container that is only on
  an `internal` network, and it gives no error when you try.
- **`egress-proxy`** makes the gateway's outbound requests and refuses hosts that aren't on your list.

Don't attach the gateway to `edge`. It would then have a direct route out, and any command that
ignores the proxy settings could use it.

## Compose Configuration

Save this as `docker-compose.override.yml` next to `docker-compose.yml`. It needs Docker
Engine 28 or later for the `isolated` mode, and Docker Compose 2.24.4 or later for `!reset`.

```yaml
# docker-compose.override.yml
networks:
  internal:
    driver: bridge
    internal: true          # no route to the internet or the LAN
    driver_opts:
      com.docker.network.bridge.gateway_mode_ipv4: isolated   # nor to the host
  edge:
    driver: bridge

services:
  gateway:
    network_mode: !reset null   # clear the host-mode default
    networks:
      - internal                # and nothing else
    environment:
      - HTTP_PROXY=http://egress-proxy:3128
      - HTTPS_PROXY=http://egress-proxy:3128
      - NO_PROXY=localhost,127.0.0.1
      - http_proxy=http://egress-proxy:3128    # some tools only read lowercase
      - https_proxy=http://egress-proxy:3128
      - no_proxy=localhost,127.0.0.1

  ingress:
    image: nginx:stable-alpine
    networks:
      - internal
      - edge
    ports:
      - "127.0.0.1:9120:8080"   # this computer only
    volumes:
      - ./config/ingress.conf:/etc/nginx/nginx.conf:ro
    restart: unless-stopped

  egress-proxy:
    image: ubuntu/squid:latest
    entrypoint: ["/usr/sbin/squid", "-N", "-f", "/etc/squid/hermes.conf"]
    networks:
      - internal
      - edge
    volumes:
      - ./config/egress.conf:/etc/squid/hermes.conf:ro
    restart: unless-stopped

  dashboard:
    profiles: [dashboard]       # deprecated, so it no longer starts by default
```

On Windows, add the same override to the Windows file:
`docker compose -f docker-compose.windows.yml -f docker-compose.override.yml up -d`.

Create both files below before you start the stack.

`config/egress.conf` is the outbound allowlist:

```
http_port 3128
pid_filename none
pinger_enable off
access_log none
cache_log /dev/stderr
cache deny all

# HTTPS tunnels to these hosts only
acl providers dstdomain -n api.openai.com
acl providers dstdomain -n api.anthropic.com
acl providers dstdomain -n openrouter.ai
acl providers dstdomain -n generativelanguage.googleapis.com
acl providers dstdomain -n api.telegram.org
acl providers dstdomain -n api.github.com

# Discord API, gateway (including resume hosts), and attachments
acl providers dstdomain -n discord.com
acl providers dstdomain -n .discord.gg
acl providers dstdomain -n cdn.discordapp.com
acl providers dstdomain -n media.discordapp.net

acl tunnel method CONNECT
acl tls port 443
acl localnet dst 0.0.0.0/8 10.0.0.0/8 100.64.0.0/10 127.0.0.0/8 169.254.0.0/16
acl localnet dst 172.16.0.0/12 192.168.0.0/16 ::1 fc00::/7 fe80::/10

http_access deny !tunnel
http_access deny !tls
http_access deny !providers
http_access deny localnet
http_access allow providers
http_access deny all
```

Keep only the `providers` entries you use. Discord needs all four lines above so the bot can
connect, resume its session and download attachments. For a ChatGPT or Codex subscription,
add `chatgpt.com` and `auth.openai.com`.

For Nous Portal, add these lines alongside the other `providers` entries. Keep the inference
host for your tier:

```
acl providers dstdomain -n portal.nousresearch.com
acl providers dstdomain -n inference-api.nousresearch.com
acl providers dstdomain -n welcome-api.nousresearch.com
```

Paid accounts use `inference-api.nousresearch.com` and free accounts use
`welcome-api.nousresearch.com`. Restart `egress-proxy` after changing the list.

`config/ingress.conf` passes Webapp traffic to the gateway, including WebSockets:

```nginx
error_log /dev/stderr crit;
events {}
http {
  access_log off;
  resolver 127.0.0.11 valid=10s ipv6=off;
  map $http_upgrade $connection_header { default upgrade; '' close; }
  server {
    listen 8080;
    # A 100 MiB file takes just over 133 MiB as base64. Hermes enforces each route's limit.
    client_max_body_size 135m;
    if ($host != 127.0.0.1) { return 403; }
    location / {
      set $gateway gateway:9120;
      proxy_pass http://$gateway;
      proxy_http_version 1.1;
      proxy_set_header Host 127.0.0.1:9120;
      proxy_set_header Upgrade $http_upgrade;
      proxy_set_header Connection $connection_header;
      proxy_set_header X-Forwarded-For "";
      proxy_set_header X-Forwarded-Proto "";
      proxy_buffering off;
      proxy_read_timeout 3600s;
    }
  }
}
```

### Turn On the Webapp

The gateway serves the Webapp on port `9120` once it is enabled and has a
[sign-in provider](../features/webapp-auth.md):

```bash
docker compose up -d
docker compose exec gateway hermes config set webapp.enabled true
docker compose exec gateway hermes config set webapp.host 0.0.0.0
docker compose exec gateway hermes config set webapp.public_url http://127.0.0.1:9120
docker compose exec gateway hermes webapp password --username admin
docker compose restart gateway
```

Then open `http://127.0.0.1:9120`, or add it as a remote gateway in Hermes Desktop. This example uses
a password because the port is only reachable from the same computer. To reach it from anywhere else,
use HTTPS and one of the other sign-in providers, as described in
[Behind a tunnel or reverse proxy](../docker.md#webapp-behind-a-proxy).

### Models Running on the Docker Host

The gateway can't reach `host.docker.internal` directly, so a model server on the host has to go
through `egress-proxy` too. For a plain HTTP server such as Ollama, add these lines to
`config/egress.conf` above `http_access deny !tunnel`:

```
acl local_model dstdomain -n host.docker.internal
acl local_model_port port 11434
http_access allow !tunnel local_model local_model_port
```

Then use `http://host.docker.internal:11434/v1` as the model's base URL. This opens everything on
that port, so give it a server that only serves models. On Linux, also give the `egress-proxy`
service `extra_hosts: ["host.docker.internal:host-gateway"]`, and make sure the model server listens
on an address that containers can reach.

## Validating the Setup

After bringing up the stack, verify isolation:

```bash
# Ignoring the proxy settings: this should be blocked
docker compose exec gateway \
  curl -s -o /dev/null --noproxy '*' --max-time 5 https://example.com \
  && echo "FAIL: direct egress is open" || echo "OK: direct egress is blocked"

# Through the proxy, a host that isn't on the list: this should be blocked
docker compose exec gateway \
  curl -s -o /dev/null --max-time 5 https://example.com \
  && echo "FAIL: the allowlist is not applied" || echo "OK: refused by the proxy"

# Through the proxy, a host on the list: this should get an answer (401 without a key)
docker compose exec gateway \
  curl -s -o /dev/null --max-time 10 https://api.openai.com/v1/models \
  && echo "OK: allowlisted host reachable" || echo "FAIL"

# From the Docker host: this should get an answer from the Webapp
curl -s -o /dev/null --max-time 5 http://127.0.0.1:9120 \
  && echo "OK: Webapp reachable" || echo "FAIL"
```

## Limitations

- **The proxies are part of the boundary:** `ingress` and `egress-proxy` can reach the internet, the
  Docker host and your LAN. Keep both images up to date, and keep the allowlist short.

- **An allowlisted host is still a way out:** the proxy checks where a request goes, not what it
  contains. A command can send data to any host on the list.

- **Everything needs the proxy:** a tool or platform adapter that ignores `HTTP_PROXY` and
  `HTTPS_PROXY` can't connect at all. If you add a new platform adapter, add its API endpoints to
  the allowlist.

- **Not a substitute for sandbox backends:** This guide isolates the agent
  *container's* network. If you use the default local terminal backend, tool
  commands execute inside the same container. For stronger isolation, combine
  network segmentation with a sandboxed terminal backend (Docker, Modal,
  Daytona).

## Related

- [SECURITY.md](https://github.com/NousResearch/hermes-agent/blob/main/SECURITY.md) — Hermes trust model and vulnerability reporting
- [Docker](../docker.md) — running Hermes in a container
- [Egress proxy](iron-proxy.md) — credential-injection firewall for the sandbox
- [docker-compose.yml](https://github.com/NousResearch/hermes-agent/blob/main/docker-compose.yml) — default compose configuration
