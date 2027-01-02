---
sidebar_position: 4
title: "Hermes Mobile"
sidebar_label: "Hermes Mobile"
description: "What Hermes Mobile is (a remote control for a Hermes Cloud or self-hosted gateway), and how to connect it to your self-hosted Hermes gateway over Tailscale Serve or Cloudflare Tunnel with Nous Portal OAuth and end-to-end encrypted push notifications."
---

# Hermes Mobile

**Hermes Mobile is a remote control for a Hermes agent that runs somewhere else.** The app does not run an agent on your phone. It connects to a **Hermes gateway** (`hermes gateway`, Webapp listener on default port `9120`), either on a computer you run yourself or on a **Hermes Cloud** machine, and shares that gateway's sessions, memory, skills, and routines with the **Hermes Desktop** app, the browser Webapp, CLI, TUI, and your messaging channels.

Installing Hermes Mobile next to Hermes Desktop does not connect the two: there is no automatic pairing, QR code, or pairing code between them. Signing in with your Nous account on the app's welcome screen shows your Hermes Cloud agents, not your own computer. For a self-hosted gateway, this guide shows how to connect over HTTPS. The app also supports an SSH tunnel to the gateway.

## Choose where your agent runs

| | Hermes Cloud | Self-hosted (your computer or server) |
|---|---|---|
| Where the agent runs | A managed machine in [Nous Portal](https://portal.nousresearch.com/cloud) | A computer or server you run |
| When the phone can reach it | Any time: the machine stays on | Only while that machine is on, awake, and running the gateway |
| What you set up | Sign in with your Nous account in the app | For the HTTPS setup in Steps 1–5: background gateway, an HTTPS tunnel (Tailscale Serve or Cloudflare Tunnel), Web access, then **Connect to a Self-Hosted Server** in the app |
| Cost | A Hermes Cloud plan or credits | No subscription needed (see the [FAQ](#do-i-need-a-subscription-to-use-hermes-mobile-with-a-self-hosted-hermes-agent)) |

Already using Hermes Desktop? **Settings → Backup & Transfer → Transfer to Hermes Cloud** copies your agents to a Hermes Cloud machine, so they stay on and show up in the app.

### Does my computer have to stay on?

With a self-hosted gateway, yes. The phone talks to the gateway on that machine, so while it sleeps, shuts down, or (on macOS and Windows, where the gateway starts at sign-in) sits at the login screen after a reboot, the app cannot reach your agent. Your options:

- **Keep the host awake.** For example, on a Mac that stays plugged in, `sudo pmset -c sleep 0` stops it sleeping on the charger (the display can still turn off).
- **Run the gateway on an always-on machine**, such as a home server or a small Linux VPS, and follow the same steps there. On Linux, the systemd linger described in Step 2 keeps the gateway running after you log out.
- **Use Hermes Cloud**, which needs no machine of your own.

Hermes Mobile cannot run the agent on the phone itself. Hermes can be installed on Android through [Termux](../getting-started/termux.md), but that package is currently marked broken, and Android may stop background processes when the screen is off.

### Hermes Mobile or a messaging channel?

[Messaging channels](./messaging/index.md) such as Telegram, Discord, Slack, and WhatsApp talk to the same gateway and agent. Telegram's default polling mode, Discord, Slack Socket Mode, and the WhatsApp linked-device bridge connect out, so they need no inbound tunnel or VPN. Telegram webhooks and the WhatsApp Business Cloud API need a public HTTPS endpoint for incoming messages. In either case the gateway must be running. They cover chatting with your agent and answering approval prompts in the chat.

Hermes Mobile connects to the gateway rather than a chat platform. In addition to chat, the app gives you:

- Your agent's chats, routines, connections, and model providers on their own screens.
- Several machines in one app: Hermes Cloud, your PC, your laptop.
- Push notifications for replies, approvals and questions, automations, and gateway status, with end-to-end encrypted previews (Step 6).
- Your Nous Portal account, plan, and credits.

If you only want to chat with your agent from your phone and it already answers on Telegram or WhatsApp, you don't need Hermes Mobile.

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
hermes gateway restart --detach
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
  2. Open **Settings → Machines → Web access**, select **My own URL**, paste your `https://<your-hostname>` address, and click **Start**.
  3. Hermes registers the Nous OAuth client automatically and displays **Running** (*"Served through your URL."*).

- **From the CLI (headless or terminal-only hosts):**

  ```bash
  hermes auth add nous
  hermes webapp register --public-url https://<your-hostname>
  hermes webapp --host 127.0.0.1 --port 9120 --no-open
  hermes gateway restart --detach   # reload public_url & OAuth registration if the Webapp was already running on 9120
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

Once connected, pair your phone with the `hermes-mobile-app-connector` plugin for push notifications. This pairing happens inside the app after Step 5 and only sets up notifications; it does not connect the app to your gateway or to Hermes Desktop.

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
- **Web access still shows Running / Serving:** Confirm **Settings → Machines → Web access** shows **Running** in Hermes Desktop, or run `hermes webapp --status` on the host and verify it prints `Serving at http://127.0.0.1:9120`. If it prints `Unavailable` or `The gateway is not running`, address the printed reason and run `hermes gateway restart`.
- **URL rejected or won't connect:** Make sure you entered `https://<your-hostname>` with **no `:9120` port** — Tailscale Serve and Cloudflare Tunnel both terminate HTTPS on standard port 443.
- **Notification pairing fails or connector plugin is missing:** Run `hermes plugins list` on your host to confirm `hermes-mobile-app-connector` is installed and enabled. If it was skipped (`security.allow_lazy_installs: false`, previously disabled/removed, or an earlier download failure), run `hermes plugins install hermes-mobile-app-connector && hermes plugins enable hermes-mobile-app-connector && hermes gateway restart --detach`, then retry **Set up notifications** in the mobile app.

For other sign-in providers (such as self-hosted OIDC or deployment session tokens) and reverse-proxy details, see [Webapp Authentication](./features/webapp-auth.md). Basic username/password auth is discouraged and should only be used as an offline/isolated LAN fallback.

## FAQ

### Where do I download the official Hermes Mobile app?

Install the app published by **Nous Research**:

- **iOS / iPadOS (Hermes Agent by Nous Research):** [App Store](https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627)
- **Android (Hermes Agent by Nous Research):** [Google Play](https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile)
- **Overview page:** [hermesagent.com/mobile](https://hermesagent.com/mobile)

Only sign in or enter API keys in apps published by **Nous Research**. If you entered credentials in an unofficial app, revoke those keys at [portal.nousresearch.com](https://portal.nousresearch.com) and update any reused passwords.

### Which phones, OS versions, and regions are supported?

- **iPhone:** iOS 26.0 and newer
- **Android:** Android 9 (API 28) and newer
- **Regions:** Available everywhere the Apple App Store and Google Play support, except restricted jurisdictions and Mainland China on iOS.

If your phone runs an older OS version, use the web app at [portal.nousresearch.com](https://portal.nousresearch.com).

### Do I need a subscription to use Hermes Mobile with a self-hosted Hermes Agent?

No. You do not need a Nous Cloud subscription to connect Hermes Mobile to your own self-hosted gateway. Choose **Connect to a Self-Hosted Server** on the welcome screen and follow Steps 1–6 above. In-app subscriptions and credit packs are only for [Hermes Cloud](https://portal.nousresearch.com/cloud) instances and Portal credits.

### Are Device Access integrations (Calendar, Health, etc.) available?

Device Access integrations (Calendar, Health, and similar on-device access) are not currently enabled. Updates will be announced in our release notes.

### Do lock-screen push notifications show message content?

No. Previews are end-to-end encrypted on your agent and decrypted only on your phone (see [Set up push notifications](#6-set-up-push-notifications)):

- **Android:** Notification channels use private lock-screen visibility with a generic locked preview while your phone is locked.
- **iOS:** When your phone is locked or the decryption key is unavailable, notifications fall back to a generic alert with no message content or actions.

### How do I cancel or restore a mobile subscription?

- **Cancel:** Deleting the app does not cancel a store subscription. Cancel directly in the [Apple App Store](https://support.apple.com/en-us/118428) or [Google Play](https://support.google.com/googleplay/answer/7018481). Access normally continues through the end of the current paid period. Note that Hermes Cloud agent hosting is separate from your subscription: cancelling does not stop or delete an existing Cloud agent, and ongoing hosting draws from account credits once the paid period ends.
- **Restore on a new phone (iOS):** Sign in to your Nous account, open the in-app shop, and tap **Restore Purchases**.
- **Restore on a new phone (Android):** Sign in with the same Google account and Nous account to sync automatically.
- **Subscription tied to another store account:** Switch your phone's store sign-in back to the Apple ID or Google account used to purchase the plan.

### Why are my existing plan or credits missing, or why is the mobile shop hidden?

- **Missing plan or credits:** You may have signed into a second Nous account (for example via a different login provider or Apple's Hide My Email). Check the email shown in the bottom-left of [portal.nousresearch.com](https://portal.nousresearch.com), then log out in Hermes Mobile, tap **Switch account**, and sign in with that exact email.
- **Mobile shop hidden:** The in-app shop is intentionally hidden when your account already has an active web subscription or an open web invoice, to prevent duplicate billing. Manage web plans and billing at [portal.nousresearch.com](https://portal.nousresearch.com).

### What are the policies on refunds, account sharing, privacy, and age?

- **Refunds:** Under our [Terms of Service](https://portal.nousresearch.com/terms), fees are non-refundable for unused or partial billing periods. For Apple App Store or Google Play purchases, submit refund requests directly through [Apple](https://reportaproblem.apple.com/) or [Google Play](https://support.google.com/googleplay/workflow/9813244). For suspected web billing errors, email `support@nousresearch.com`.
- **Sharing:** Under our [Terms of Service](https://portal.nousresearch.com/terms), personal accounts are for one person. Teams should assign each member their own seat on a team account.
- **Privacy & Privacy Mode:** See our [Privacy Policy](https://portal.nousresearch.com/privacy). Enable **Privacy Mode** in Portal Account Settings to opt out of inference payload storage and training. Email `privacy@nousresearch.com` for data exports or privacy requests.
- **Minimum age:** Users must be at least 13 years old (or the higher local age of digital consent); ages 13 to 17 require parent or guardian permission, supervision, and payment details.
- **Delete account:** In Hermes Mobile, open **Settings → Nous Portal** (Account page), tap the `...` menu, and select **Delete Account** (takes effect 7 days after confirmation). Cancel any Apple App Store or Google Play subscription in the store first so billing stops.

### Need help?

- **Community support:** Join the [Nous Research Discord](https://discord.gg/NousResearch) for setup questions and general troubleshooting (do not share account or billing details in public channels).
- **Account or billing support:** Email `support@nousresearch.com` from the email on your Nous account (or include the email shown in the bottom-left of [portal.nousresearch.com](https://portal.nousresearch.com)).
- **Privacy requests:** Email `privacy@nousresearch.com`.
