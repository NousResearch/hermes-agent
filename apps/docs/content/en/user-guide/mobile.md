---
sidebar_position: 4
title: "Hermes Mobile"
sidebar_label: "Hermes Mobile"
description: "Connect the Hermes Mobile app to your self-hosted gateway over Tailscale Serve or Cloudflare Tunnel, sign in with Nous Portal OAuth, and configure end-to-end encrypted push notifications."
---

# Hermes Mobile

The Hermes Mobile app connects directly to the same **Hermes gateway** (`hermes gateway`, Webapp listener on default port `9120`) that powers Hermes Desktop, the browser Webapp, CLI, TUI, and your messaging channels — sharing the same sessions, memory, skills, and routines.

:::tip[Prefer zero-setup hosting?]
If you don't want to self-host, configure a tunnel, or keep a computer awake as a background service, **[Hermes Cloud](https://portal.nousresearch.com/cloud)** in Nous Portal gives you a one-click managed Hermes instance you can connect to from Hermes Mobile and Hermes Desktop.
:::

## 1. Update Hermes on your host machine

Run `hermes update` on the computer running Hermes:

```bash
hermes update
```

Updating to the latest Hermes automatically installs and enables the official **Hermes Mobile** connector plugin (`hermes-mobile-app-connector`), which handles pairing and end-to-end encrypted push notification previews.

## 2. Make sure the gateway runs in the background

Your phone connects to the gateway running on your host machine. Make sure it stays up in the background:

- **In Hermes Desktop:** Open **Settings → System → Startup** and enable **Run Hermes in the background at login**.
- **From the CLI:** Check whether the service is already installed and running first:

  ```bash
  hermes gateway status
  ```

  Look for an enabled, active running service (on Linux systemd, `enabled` and `active (running)`). If no gateway service is installed yet, install and start it:

  ```bash
  hermes gateway install
  hermes gateway start
  ```

**Platform notes:**

- **Linux (systemd):** `hermes gateway install` tries `loginctl enable-linger <user>` without `sudo` first so the user service survives logout and starts at boot. Only if your system denies non-root lingering (or `loginctl` fails) do you need to run `sudo loginctl enable-linger $USER` manually.
- **macOS (launchd):** Installs a LaunchAgent (`~/Library/LaunchAgents/ai.hermes.gateway.plist`) that starts automatically when you sign in.
- **Windows (Task Scheduler):** Installs a Scheduled Task triggered **at login, not at boot**. After a reboot, sign in to your Windows account so the gateway starts.

## 3. Expose the gateway Webapp over HTTPS with Nous Portal OAuth

Keep `webapp.host` bound to loopback (`127.0.0.1`, port `9120`) and front it with an HTTPS tunnel using **Nous Portal OAuth** (`hermes auth add nous` + `hermes webapp register --public-url`). Choose either **Tailscale Serve** (private tailnet-only HTTPS) or **Cloudflare Tunnel** (no VPN app required on your phone).

### Option A: Tailscale Serve (recommended — private tailnet)

Tailscale Serve terminates tailnet-only HTTPS at `https://<machine>.<tailnet>.ts.net` and forwards traffic to `http://127.0.0.1:9120` without exposing your gateway to the public internet.

1. Install and sign in to [Tailscale](https://tailscale.com/) on both your host computer and your phone.
   - **MagicDNS** is enabled by default on tailnets created since October 2022.
   - **HTTPS Certificates** must be enabled in your Tailscale admin console. If not yet enabled, `tailscale serve` prints a browser consent URL when you run it.
2. Check existing Serve routes first so you don't overwrite an existing port-443 mapping:

   ```bash
   tailscale serve status
   ```

3. Sign in to Nous Portal, register your `ts.net` URL, start the gateway Webapp on loopback `9120`, verify it is serving, and attach Tailscale Serve:

   ```bash
   hermes auth add nous
   hermes webapp register --public-url https://<machine>.<tailnet>.ts.net
   hermes webapp --host 127.0.0.1 --port 9120 --no-open
   hermes webapp --status
   tailscale serve --bg http://127.0.0.1:9120
   ```

:::danger[Never use `tailscale funnel` for private access]
Use **`tailscale serve`**, never `tailscale funnel`. Funnel exposes your gateway to the public internet, whereas `tailscale serve` restricts access strictly to devices signed into your tailnet.
:::

:::note[Certificate Transparency logs]
Enabling Tailscale HTTPS certificates publishes your `*.ts.net` hostname in public Certificate Transparency (CT) logs. Outsiders still cannot connect to a `tailscale serve` endpoint because it only accepts traffic from your tailnet.
:::

### Option B: Cloudflare Tunnel (no VPN app on your phone)

Cloudflare Tunnel reaches your host over an outbound connection from `cloudflared` and also gives you remote browser access to the Hermes Webapp at the same `https://<your-hostname>` URL with no extra setup.

1. Create a [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/) and add a published application route pointing `https://<your-hostname>` to `http://127.0.0.1:9120` (keeping `webapp.host: 127.0.0.1` when `cloudflared` runs on the same machine).
2. Sign in to Nous Portal, register your hostname, start the Webapp on loopback `9120`, and verify status:

   ```bash
   hermes auth add nous
   hermes webapp register --public-url https://<your-hostname>
   hermes webapp --host 127.0.0.1 --port 9120 --no-open
   hermes webapp --status
   ```

3. If `cloudflared` runs on **another machine or container** on your LAN rather than on the same host over `127.0.0.1`, bind the Webapp to a reachable interface and add the proxy's IP or dedicated subnet to `dashboard.trusted_proxies` in `~/.hermes/config.yaml` (see [Public URL and trusted proxies](./features/webapp-auth.md#public-url-and-trusted-proxies)).

:::danger[Never port-forward port `9120` on your router]
Do not open or forward port `9120` directly to the internet on your router. Always front remote access with HTTPS through a tunnel or reverse proxy (`webapp.public_url`) and an OAuth sign-in provider.
:::

## 4. Connect the Hermes Mobile app

- **Over Tailscale Serve:**
  1. Open the **Tailscale** app on your phone and confirm it is connected.
  2. Open **Hermes Mobile** and enter your full URL: `https://<machine>.<tailnet>.ts.net` (**with no port number**).
  3. Sign in with your **Nous account**.
- **Over Cloudflare Tunnel:**
  1. Open **Hermes Mobile** and enter your full URL: `https://<your-hostname>` (**with no port number**).
  2. Sign in with your **Nous account**.

## 5. Set up push notifications

Once connected, pair your phone with the `hermes-mobile-app-connector` plugin for push notifications:

1. In Hermes Mobile, open **Settings → Notifications** and select your server to pair.
2. Under **Notify Me About**, pick the events that should alert your phone:
   - **Agent Replies**
   - **Approvals & Questions**
   - **Automations & Deliveries**
   - **Gateway Status**
3. Set **Desktop Messages** to **Always**, **Only when I’m away**, or **Never**. Choosing **Only when I’m away** skips routine alerts while you are active at your computer (approvals and questions still notify).
4. Toggle **Sub-agent Completions** if you want alerts when delegated sub-agents finish.

**End-to-end encrypted previews:** Notification previews are encrypted end to end with **AES-256-GCM** using a key shared during pairing. If encrypted previews are unavailable, Hermes sends a content-free alert rather than plaintext.

## Troubleshooting

- **Can't reach the server over Tailscale:** Open the Tailscale app on your phone, confirm the VPN is connected, and check that your host appears online.
- **Connection times out when away from home:** Make sure the host computer is awake and logged in (macOS LaunchAgents and Windows Task Scheduler tasks start at login; on Linux check that `hermes gateway status` reports systemd linger enabled).
- **Gateway or Webapp isn't serving:** Run `hermes webapp --status` on the host and confirm it prints `Serving at ...`. If it prints `Unavailable` or `The gateway is not running`, address the printed reason and run `hermes gateway restart`.
- **URL rejected or won't connect:** Make sure you entered `https://<your-hostname>` with **no `:9120` port** — Tailscale Serve and Cloudflare Tunnel both terminate HTTPS on standard port 443.

For additional sign-in providers (self-hosted OIDC, deployment session tokens, or trusted-LAN username/password) and reverse-proxy details, see [Webapp Authentication](./features/webapp-auth.md).
