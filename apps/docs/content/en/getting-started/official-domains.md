---
title: Official Domains & Phishing Safety
description: How to verify you are using genuine Hermes Agent resources, and how to spot impersonation scams.
---

# Official Domains & Phishing Safety

Hermes Agent's popularity has attracted impersonation campaigns: fake "Hermes" websites, GitHub accounts that mass-mention contributors with shortlinks, and cold emails offering "credits" on lookalike products. This page lists the official sources so you can check anything that claims to be Hermes Agent.

## Official sources

Nous Research operates `hermesagent.com`, plus `nousresearch.com` and its subdomains. The ones Hermes Agent uses:

| Address | What it is |
|---|---|
| [hermesagent.com](https://hermesagent.com/) | The Hermes website: documentation, Desktop downloads, and the `install.sh` / `install.ps1` installers. The docs moved here from `hermes-agent.nousresearch.com` in December 2026 |
| [hermes-agent.nousresearch.com](https://hermes-agent.nousresearch.com/) | The previous address. Its website, documentation, and Desktop pages now redirect to `hermesagent.com`, and it still serves the `install.sh` / `install.ps1` installers |
| `hermes-assets.nousresearch.com` | Release artifacts: Desktop packages and updates, the Termux APT repository, installer mirrors |
| [portal.nousresearch.com](https://portal.nousresearch.com/) | Nous Portal: account sign-in, subscriptions, billing |
| `inference-api.nousresearch.com` | The Nous inference API Hermes calls when you use the Nous provider (no web page) |
| [nousresearch.com](https://nousresearch.com/) | Nous Research website |

Outside `nousresearch.com`:

- **GitHub:** the [NousResearch organization](https://github.com/NousResearch) and its [hermes-agent repository](https://github.com/NousResearch/hermes-agent) (source, releases, the Nix flake). Raw files from that repository are served from `raw.githubusercontent.com/NousResearch/hermes-agent/...`; that is the same repository, not a separate source. Any other account or repository is not ours.
- **Docker Hub:** the [`nousresearch/hermes-agent`](https://hub.docker.com/r/nousresearch/hermes-agent) image, published by the repository's release workflow; tags containing `-pr<N>-` are pull-request previews, not releases (see [Docker](../user-guide/docker.md)). Only the `nousresearch` namespace is official; images under other names or registries are not.
- **X (Twitter):** [@NousResearch](https://x.com/NousResearch)
- **Discord:** [discord.gg/NousResearch](https://discord.gg/NousResearch)

## Official app store listings

Nous Research publishes Hermes in these stores. Before you install, check that the publisher is **Nous Research**:

| Store | App | What it is |
|---|---|---|
| [App Store](https://apps.apple.com/us/app/hermes-agent-by-nous-research/id6807440627) | Hermes Agent by Nous Research | [Hermes Mobile](../user-guide/mobile.md) for iPhone and iPad |
| [Google Play](https://play.google.com/store/apps/details?id=ai.nousresearch.hermes.mobile) | Hermes Agent by Nous Research | [Hermes Mobile](../user-guide/mobile.md) for Android |
| [Microsoft Store](https://apps.microsoft.com/detail/9PMXK8CZC7KR) | Hermes Agent | [Hermes Desktop](../user-guide/desktop.md) for Windows |
| [Microsoft Marketplace](https://marketplace.microsoft.com/en-us/product/WA200013263) | Hermes Agent Enterprise | The Hermes app for Microsoft Teams |

The official download pages are [hermesagent.com/mobile](https://hermesagent.com/mobile) and [hermesagent.com/desktop](https://hermesagent.com/desktop).

## Installing from an official source

The script installers are served from `hermesagent.com`:

```bash
# Linux / macOS / WSL2
curl -fsSL https://hermesagent.com/install.sh | bash
```

```powershell
# Windows (native)
iex (irm https://hermesagent.com/install.ps1)
```

The other supported routes also stay on official sources: Desktop packages download from the [Hermes website](https://hermesagent.com/), Termux uses the signed APT repository on `hermes-assets.nousresearch.com` (see the [Termux guide](./termux.md), not the script above), Nix builds from the GitHub repository (see [Nix & NixOS](./nix-setup.md)), and Docker pulls `nousresearch/hermes-agent` from Docker Hub. Some guides fetch `install.ps1` straight from the repository at `raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.ps1`; it is the same script.

If an installer, download, image, or "portal" is hosted anywhere other than the sources listed on this page, treat it as untrusted.

## Not official

- **Any domain that is not `hermesagent.com`, `nousresearch.com`, or a subdomain of `nousresearch.com`** (apart from the accounts listed above), even when it contains "hermes" or "hermes-agent" (`.icu`, `.org`, `.ai` and other variants), copies the branding, or says it "points to official docs". Only the exact host `hermesagent.com` is official; variations of it, such as an added hyphen or a different ending, are not. Read the whole host name: `hermes-agent.nousresearch.com.example.net` is not a Nous Research subdomain, and `hermesagent.com.example.net` is not ours either.
- **Apps in any store that aren't published by Nous Research.** Some use the Hermes name, and some are community-built clients for a self-hosted gateway, but they aren't ours. Only sign in or enter API keys in apps published by Nous Research (see the [Hermes Mobile FAQ](../user-guide/mobile.md)).
- **Cryptocurrency tokens.** There is **no Hermes Agent or Nous Research token**. Any account or site promoting one is a scam.
- **GitHub accounts that mass-mention users** in discussions or issues with "community notice" posts and URL-shortener links (`goo.su`, `bit.ly`, etc.). Genuine project announcements never arrive as mass @-mentions with shortlinks.
- **Unsolicited emails** offering credits, hosted "multiplayer Hermes" products, or partnership deals that name-drop the project to build trust.

## If you receive a suspicious message

1. **Don't click** shortened or off-domain links; don't enter credentials or connect wallets.
2. **Report the account** to GitHub (`Report abuse` on the profile) or the relevant platform.
3. **Check the host name** against the rule above: if it is not `hermesagent.com`, `nousresearch.com`, or a subdomain of `nousresearch.com`, and not one of the accounts listed here, it isn't ours.
4. Optionally flag it in the [Nous Research Discord](https://discord.gg/NousResearch) or an issue so others see it, but note that impersonation campaigns are external abuse: they're handled by platform reports, not code changes.

Hermes Agent is MIT-licensed and free to self-host. Nobody legitimate will ever ask you to pay for the open-source agent itself, claim "your account has credits waiting", or DM you an alternate download link.
