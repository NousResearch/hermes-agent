---
sidebar_position: 15
title: "Deploy on Railway"
description: "Run Hermes Agent 24/7 on Railway with the official Docker image, a persistent volume and the Webapp behind Nous Portal sign-in, or start from a one-click community template"
---

# Deploy on Railway

[Railway](https://railway.com) can run the official `nousresearch/hermes-agent` image as an always-on service, so the messaging gateway, cron jobs and the [Webapp](../user-guide/desktop.md#use-the-desktop-workspace-from-a-browser) keep running when your computer is off. This guide sets up one service with a persistent volume and the Webapp behind Nous Portal sign-in. For a ready-made setup, see [One-Click Railway Deployment](#one-click-railway-deployment) at the end.

## Prerequisites

- A Railway account on the **Hobby plan or higher**. Hermes needs about 1 GB of memory ([Docker → Resource limits](../user-guide/docker.md#resource-limits)), and Railway's Free plan allows 0.5 GB per service.
- A Nous Portal account for Webapp sign-in, or another [sign-in provider](../user-guide/features/webapp-auth.md).
- A shell in the service: the [Railway CLI](https://docs.railway.com/cli) (`railway login`, then `railway link` to pick the project and service; register an SSH key once with `railway ssh keys add`).

## 1. Create the service

1. In a Railway project, add a service from the Docker image `nousresearch/hermes-agent:<version>`. Pin a release tag such as `v1.0.5` rather than `latest`, so upgrades happen when you choose.
2. Set the service's **start command** to:

   ```sh
   /opt/hermes/docker/entrypoint-dispatch.sh gateway run
   ```

   Railway's start command replaces the image's `ENTRYPOINT`, so keep the image's own entrypoint in front of `gateway run`. It starts s6-overlay, which supervises the gateway and drops privileges to the `hermes` user ([Docker → Running in gateway mode](../user-guide/docker.md#running-in-gateway-mode)). Railway lists s6's startup messages as errors because they go to stderr; `gateway is now running under s6 supervision` means it worked.
3. Attach a volume mounted at **`/opt/data`**. It holds config, keys, sessions, memories and skills ([Docker → Persistent volumes](../user-guide/docker.md#persistent-volumes)).
4. Under **Settings → Networking**, generate a domain that targets port **`9120`**, the Webapp's port.

Keep the service at one replica: all of Hermes' state lives on that one volume.

## 2. Turn on the Webapp

Open a shell in the running service with `railway ssh`. `hermes` commands there run as the `hermes` user automatically, so files on the volume keep the right owner ([Docker → `docker exec` automatically drops to the `hermes` user](../user-guide/docker.md#docker-exec-automatically-drops-to-the-hermes-user)). Point the Webapp at your Railway domain and trust Railway's edge proxy:

```sh
hermes config set webapp.enabled true
hermes config set webapp.host 0.0.0.0
hermes config set webapp.port 9120
hermes config set webapp.public_url https://<your-service>.up.railway.app
hermes config set dashboard.trusted_proxies '["100.64.0.0/10"]'
```

- **`public_url`**: Railway terminates HTTPS at its edge and forwards plain HTTP to the container, so this must be the `https://` address. Hermes uses it for the sign-in callback and for the allowed `Host` and `Origin` ([Configuration → Webapp](../user-guide/configuration.mdx#webapp)).
- **`trusted_proxies`**: Railway's edge connects to the container from addresses in `100.64.0.0/10`. Trusting that range lets Hermes see the original `https` and mark its sign-in cookies `Secure` ([Docker → Behind a tunnel or reverse proxy](../user-guide/docker.md#webapp-behind-a-proxy)).

Until a sign-in provider is set up in the next step, Hermes refuses to serve the Webapp on a public address, so the domain shows Railway's "Application failed to respond" page.

## 3. Add sign-in

A public address always requires a sign-in provider. Sign in to [Nous Portal](https://portal.nousresearch.com) in your browser first, then run:

```sh
hermes auth add nous
hermes webapp register --public-url https://<your-service>.up.railway.app
hermes gateway restart
```

`hermes auth add nous` prints a link and a code to approve in the Portal. Open `https://<your-service>.up.railway.app` and sign in with the same Nous account ([One owner per Hermes](../user-guide/features/webapp-auth.md#one-owner-per-hermes)). To check from the shell, `hermes webapp --status` should report that it is serving.

:::warning
Don't use Hermes' built-in username-and-password sign-in on a public Railway domain. [Webapp Authentication](../user-guide/features/webapp-auth.md#username-password) reserves it for isolated LANs.
:::

## 4. Connect providers and chat apps

The rest happens in the Webapp: choose a model provider, then add Telegram, Discord, Slack or another chat app under **Connections → Messaging**. Everything is saved to the volume.

## Updating

Change the image tag to the new release and redeploy. The volume is kept, and Hermes migrates `config.yaml` on start, writing timestamped backups first ([Docker → Upgrading](../user-guide/docker.md#upgrading)). For a full copy before an upgrade, use **Settings ▸ Backup & Transfer** in the Webapp ([Backup & Transfer](../user-guide/backup-and-transfer.md)).

## Railway notes

- **Email:** Railway blocks outbound SMTP below its Pro plan, so the Email channel can't send replies on Free, Trial or Hobby.
- **OpenAI-compatible API:** the image runs Hermes' [API server](../user-guide/features/api-server.md) on `127.0.0.1:8642`, with a key it generates on first start in `/opt/data/.env`. That file overrides Railway variables, so read the key there (`grep API_SERVER_KEY /opt/data/.env`) rather than setting one in Railway. The API can use the agent's tools, including terminal commands, so read the API server page before exposing it.
- **Logs:** `railway logs` shows the supervised gateway's output.

## One-Click Railway Deployment

For a ready-made setup:

**[Hermes Agent template](https://railway.com/deploy/hermes-agent-ai)**: a community-maintained template ([source](https://github.com/praveen-ks-2001/hermes-agent-template)), not an official Nous Research deployment path. It runs a pinned, tested Hermes release with the Webapp behind its own sign-in (a password you set when deploying), and adds a status page with logs, approval of who can message your bots, and an automatic backup before each upgrade.
