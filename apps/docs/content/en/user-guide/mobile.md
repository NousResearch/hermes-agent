---
sidebar_position: 4
title: "Hermes Mobile"
sidebar_label: "Hermes Mobile"
description: "Connect the Hermes Mobile app to your self-hosted Hermes gateway over Tailscale Serve or Cloudflare Tunnel with Nous Portal OAuth and end-to-end encrypted push notifications."
---

# Hermes Mobile

The **Hermes Mobile** app connects directly to the same **Hermes gateway** (`hermes gateway`, Webapp listener on default port `9120`) that powers the **Hermes Desktop** app, the browser Webapp, CLI, TUI, and your messaging channels — sharing the same sessions, memory, skills, and routines.

:::tip[Want a turnkey setup without self-hosting?]
If you don't want to self-host, configure a tunnel, or keep a computer awake as a background service, **[Hermes Cloud](https://portal.nousresearch.com/cloud)** in Nous Portal gives you a turnkey one-click managed Hermes instance you can connect to directly from the **Hermes Mobile** app, the **Hermes Desktop** app, and browsers.
:::

## 1. Update Hermes on your host machine

Update Hermes directly inside the **Hermes Desktop** app, or run `hermes update` from a terminal:

```bash
hermes update
```

On default installs, updating to the latest Hermes automatically installs and enables the official **Hermes Mobile** connector plugin (`hermes-mobile-app-connector`), which handles device pairing and end-to-end encrypted push notification previews. Automatic installs are skipped if `security.allow_lazy_installs` is disabled, if you previously disabled or removed the plugin, or if the catalog download failed — you can check or install it manually before pairing notifications in Step 6:

```bash
hermes plugins list
# If missing or disabled:
hermes plugins install hermes-mobile-app-connector
hermes plugins enable hermes-mobile-app-connector
hermes gateway restart
```

## 2. Make sure the gateway runs in the background

Your phone connects to the **Hermes gateway** running on your host machine. Recent Hermes installs offer to set up the background gateway automatically, so check if it is already running first:

- **In the Hermes Desktop app:** Open **Settings → System → Startup** and make sure **Run Hermes in the background at login** is turned on.
- **From the CLI:** Check whether the gateway service is already installed and active:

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

## 3. Set up a private HTTPS tunnel (Tailscale Serve or Cloudflare Tunnel)

Keep `webapp.host` bound to loopback (`127.0.0.1`, port `9120`) and front the gateway Webapp with **Tailscale Serve** or **Cloudflare Tunnel** — the two recommended safe remote-access methods.

:::danger[Never directly port-forward Hermes to the web without SSL/TLS]
**Never directly port-forward port `9120` on your router or firewall to the public internet without a reverse proxy or tunnel terminating SSL/TLS in front of it.** The gateway Webapp listens on plain HTTP (`127.0.0.1:9120`); exposing it directly leaks session tokens, sign-in traffic, and full agent control over the wire. Always use **Tailscale Serve** or **Cloudflare Tunnel** below (or a TLS-terminating reverse proxy such as Caddy, nginx, or Traefik) paired with **Nous Portal OAuth**.
:::

### Option A: Tailscale Serve (recommended — private tailnet)

Tailscale Serve terminates tailnet-only HTTPS at `https://<machine>.<tailnet>.ts.net` and forwards traffic to `http://127.0.0.1:9120` without exposing your gateway to the public internet.

1. Install and sign in to [Tailscale](https://tailscale.com/) on both your host computer and your phone.
   - **MagicDNS** is enabled by default on new tailnets.
   - If **Serve** or **HTTPS Certificates** are not yet enabled on your tailnet, `tailscale serve` prints a one-click browser approval link — open it once to approve, then re-run the command.
2. Check existing Serve routes first so you don't overwrite an existing port-443 app, then start Tailscale Serve for port `9120`:

   ```bash
   tailscale serve status
   tailscale serve --bg 9120
   tailscale serve status
   ```

3. Copy the `https://<machine>.<tailnet>.ts.net` URL printed in the output for Step 4.

:::danger[Never use `tailscale funnel` for private access]
Use **`tailscale serve`**, never `tailscale funnel`. Funnel exposes your gateway to the public internet, whereas `tailscale serve` restricts access strictly to devices signed into your tailnet.
:::

:::note[Certificate Transparency logs]
Enabling Tailscale HTTPS certificates publishes your `*.ts.net` hostname in public Certificate Transparency (CT) logs. Outsiders still cannot connect to a `tailscale serve` endpoint because it only accepts traffic from your tailnet.
:::

### Option B: Cloudflare Tunnel (recommended — no VPN app on your phone)

Cloudflare Tunnel reaches your host over an outbound connection from `cloudflared` (no open router ports and no VPN app required on your phone) and also gives you remote browser and Hermes Desktop access to the same `https://<your-hostname>` URL with no extra setup.

**Prerequisites:** a free Cloudflare account and a domain on Cloudflare DNS. *(If you don't own a domain, use **Option A: Tailscale Serve** above for a free `.ts.net` hostname.)*

1. In the [Cloudflare dashboard](https://dash.cloudflare.com/), go to **Networking → Tunnels** → **Create a tunnel** and name it (e.g. `hermes`).
2. Under **Setup Environment**, pick your host's OS and architecture and run the commands under **Install and Run** in a terminal on your Hermes host — this installs `cloudflared` as a background service (macOS, Linux, Windows, or Docker; see [Cloudflare Tunnel docs](https://developers.cloudflare.com/tunnel/get-started/)). Once connected, select **Continue**.
3. On the tunnel's **Routes** tab, select **Add route** → **Published application**, pick your subdomain (`https://<your-hostname>`), set **Service URL** to `http://127.0.0.1:9120` (keeping `webapp.host: 127.0.0.1` when `cloudflared` runs on the same machine), and select **Add route**.
4. Keep two gotchas in mind:
   - **Use a named tunnel, not a quick tunnel (`cloudflared tunnel --url …`):** quick-tunnel `trycloudflare.com` URLs rotate on every restart and break your registered Nous Portal OAuth callback.
   - **Do not layer Cloudflare Access in front of this route:** Hermes Mobile and Hermes Desktop need direct access to the Webapp's Nous Portal OAuth gate without an extra Cloudflare Access login wall in front.
5. If `cloudflared` runs on **another machine or container** on your LAN rather than on the same host over `127.0.0.1`, bind the Webapp to a reachable interface and add the proxy's IP or dedicated subnet to `dashboard.trusted_proxies` in `~/.hermes/config.yaml` (see [Public URL and trusted proxies](./features/webapp-auth.md#public-url-and-trusted-proxies)).

## 4. Enable Nous Portal OAuth and Web access

Authenticate with **Nous Portal OAuth** (strongly recommended over basic username/password auth) and register the `https://` URL from Step 3 either in **Hermes Desktop** or from the **CLI**:

- **In the Hermes Desktop app:**
  1. Open **Settings → Providers** (`Accounts` tab) and sign in to **Nous Portal** (confirm it shows **Connected**).
  2. Open **Settings → Web access**, select **My own URL**, paste your `https://<your-hostname>` address, and click **Start**.
  3. Hermes registers the Nous OAuth client automatically and displays **Running** (*"Served through your URL."*).

- **From the CLI (headless or terminal-only hosts):**

  ```bash
  hermes auth add nous
  hermes webapp register --public-url https://<your-hostname>
  hermes webapp --host 127.0.0.1 --port 9120 --no-open
  hermes gateway restart   # reload public_url & OAuth registration if the Webapp was already running on 9120
  hermes webapp --status
  ```

  Confirm `hermes webapp --status` reports `Serving at http://127.0.0.1:9120` (restarting the gateway guarantees the listener picked up your new `webapp.public_url` and OAuth registration).

## 5. Connect the Hermes Mobile app

- **Over Tailscale Serve:**
  1. Open the **Tailscale** app on your phone and confirm it is **Connected** and shows your host peer.
  2. Open **Hermes Mobile** and tap **Connect to a Self-Hosted Server**.
  3. Under **Direct**, enter your full address: `https://<machine>.<tailnet>.ts.net` (**no port number**). Hermes detects Nous Portal sign-in automatically and switches **Method** to **Browser**.
  4. Tap **Connect**, sign in with your **Nous account**, and choose which agents you want available on your phone.
- **Over Cloudflare Tunnel:**
  1. Open **Hermes Mobile** and tap **Connect to a Self-Hosted Server**.
  2. Under **Direct**, enter your full address: `https://<your-hostname>` (**no port number**).
  3. Tap **Connect**, sign in with your **Nous account**, and choose your agents.

## 6. Set up push notifications

Once connected, pair your phone with the `hermes-mobile-app-connector` plugin for push notifications:

1. In Hermes Mobile, open **Settings → Notifications**, scroll to **Instances**, tap your server, allow notifications if prompted by your phone, and tap **Set up notifications**.
   Once paired, the status card shows **Paired on this device.** (`THIS DEVICE: Paired`, `PLUGIN: Up to date`, `SERVER PLATFORM: Connected`).
2. Under **Notify Me About**, pick the events that should alert your phone:
   - **Agent Replies**
   - **Approvals & Questions**
   - **Automations & Deliveries**
   - **Gateway Status**
3. Under **Message Sources**, set **Desktop Messages** to **Always**, **Only when I’m away**, or **Never**. Choosing **Only when I’m away** skips routine alerts while you are active at your computer (approvals and questions still notify).
4. Toggle **Sub-agent Completions** separately if you want alerts when delegated sub-agents finish, then tap **Send Test** to verify delivery.

**End-to-end encrypted previews:** Notification previews are encrypted end to end with **AES-256-GCM** on your agent and decrypted on your phone — the push relay and OS push providers cannot read them. If encrypted previews are unavailable, Hermes sends a content-free alert rather than plaintext.

## Troubleshooting

If your phone can't connect later, check these first:

- **Tailscale is connected on your phone:** Open the Tailscale app, confirm the VPN toggle is on, and verify your host peer appears online.
- **Your host computer is awake and logged in:** Keep **Run Hermes in the background at login** enabled in **Settings → System → Startup** (macOS LaunchAgents and Windows Task Scheduler tasks start at login; on Linux check `hermes gateway status` to confirm systemd linger is active).
- **Web access still shows Running / Serving:** Confirm **Settings → Web access** shows **Running** in Hermes Desktop, or run `hermes webapp --status` on the host and verify it prints `Serving at http://127.0.0.1:9120`. If it prints `Unavailable` or `The gateway is not running`, address the printed reason and run `hermes gateway restart`.
- **URL rejected or won't connect:** Make sure you entered `https://<your-hostname>` with **no `:9120` port** — Tailscale Serve and Cloudflare Tunnel both terminate HTTPS on standard port 443.
- **Notification pairing fails or connector plugin is missing:** Run `hermes plugins list` on your host to confirm `hermes-mobile-app-connector` is installed and enabled. If it was skipped (`security.allow_lazy_installs: false`, previously disabled/removed, or an earlier download failure), run `hermes plugins install hermes-mobile-app-connector && hermes plugins enable hermes-mobile-app-connector && hermes gateway restart`, then retry **Set up notifications** in the mobile app.

For other sign-in providers (such as self-hosted OIDC or deployment session tokens) and reverse-proxy details, see [Webapp Authentication](./features/webapp-auth.md). Basic username/password auth is discouraged and should only be used as an offline/isolated LAN fallback.
