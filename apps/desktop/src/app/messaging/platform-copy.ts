import type { MessagingCatalogPlatform, MessagingEnvVarInfo, MessagingPlatformInfo, PairingUser } from '@/hermes'
import type { Translations } from '@/i18n'
import { messagingMetadata } from '@/i18n/messaging-metadata'

const FIELD_COPY: Record<string, { advanced?: boolean }> = {
  TELEGRAM_PROXY: { advanced: true },
  DISCORD_REPLY_TO_MODE: { advanced: true },
  DISCORD_ALLOW_ALL_USERS: { advanced: true },
  DISCORD_HOME_CHANNEL: { advanced: true },
  DISCORD_HOME_CHANNEL_NAME: { advanced: true },
  BLUEBUBBLES_ALLOW_ALL_USERS: { advanced: true },
  MATTERMOST_ALLOW_ALL_USERS: { advanced: true },
  MATTERMOST_HOME_CHANNEL: { advanced: true },
  QQ_ALLOW_ALL_USERS: { advanced: true },
  QQBOT_HOME_CHANNEL: { advanced: true },
  QQBOT_HOME_CHANNEL_NAME: { advanced: true },
  WHATSAPP_ENABLED: { advanced: true },
  WHATSAPP_MODE: { advanced: true }
}

export function fieldCopy(field: MessagingEnvVarInfo, m: Translations['messaging']) {
  const copy = FIELD_COPY[field.key] || {}
  const localized = m.fieldCopy[field.key] || {}

  return {
    label: localized.label || field.prompt || field.key,
    help: localized.help || field.description,
    placeholder: localized.placeholder || localized.label || field.prompt,
    advanced: Boolean(copy.advanced || field.advanced)
  }
}

/** Stable row identity: a user id is only unique within its platform. */
export const pairingKey = (user: PairingUser) => `${user.platform}:${user.user_id}`

export const pairingLabel = (user: PairingUser) => user.user_name || user.user_id

const PLATFORM_INTRO: Record<string, string> = {
  telegram:
    'In Telegram, talk to @BotFather, run /newbot, and copy the token it gives you. Then grab your numeric user ID from @userinfobot.',
  discord:
    'Open the Discord Developer Portal, create an application, add a Bot, then copy its token. Invite the bot to your server with the right scopes.',
  slack:
    'Create a Slack app, enable Socket Mode, install it to your workspace, then copy the bot token and app-level token.',
  mattermost:
    'On your Mattermost server, create a bot account or personal access token, then paste the server URL and token here.',
  matrix: 'Sign in to your homeserver with the bot account, then copy the access token, user ID, and homeserver URL.',
  signal:
    'Run a signal-cli REST bridge somewhere reachable, then point Hermes at the URL and the registered phone number.',
  whatsapp:
    'Start the WhatsApp bridge that ships with Hermes, scan the QR code on first run, then enable the platform.',
  bluebubbles:
    'Run BlueBubbles Server on a Mac with iMessage, expose its API, then point Hermes at the URL with the server password.',
  homeassistant:
    'In Home Assistant, open your profile and create a long-lived access token. Paste it here along with your HA URL.',
  email:
    'Use a dedicated mailbox. For Gmail/Workspace, create an app password and use imap.gmail.com / smtp.gmail.com.',
  sms: 'Get your Twilio Account SID and Auth Token from the Twilio console, plus a phone number that can send SMS.',
  dingtalk: 'Create a DingTalk app in the developer console, then copy the Client ID (App key) and Client Secret here.',
  feishu:
    'Create a Feishu / Lark app, configure the bot capability, and copy the App ID, App secret, and event encryption keys.',
  wecom:
    'Add a group robot in WeCom and copy its webhook key as WECOM_BOT_ID. Send-only — use the WeCom (app) option for two-way.',
  wecom_callback:
    'Set up a WeCom self-built app, expose its callback URL, and provide the corp ID, secret, agent ID, and AES key.',
  weixin:
    "Run `hermes gateway setup`, select Weixin, then scan and confirm the QR code with a personal WeChat account. Hermes connects through Tencent's iLink Bot API and saves the credentials.",
  qqbot: 'Register an app on the QQ Open Platform (q.qq.com) and copy the App ID and Client Secret.',
  api_server:
    'Expose Hermes as an OpenAI-compatible API. Set an auth key, then point Open WebUI / LobeChat / etc. at the host:port.',
  webhook:
    'Run an HTTP server that other tools (GitHub, GitLab, custom apps) can POST to. Use the secret to verify signatures.'
}

export const introCopy = (platform: MessagingPlatformInfo, m: Translations['messaging'], locale: string) =>
  m.platformIntro[platform.id] ||
  messagingMetadata(locale)?.intros[platform.id] ||
  PLATFORM_INTRO[platform.id] ||
  platform.description

export function localizePlatforms(platforms: MessagingPlatformInfo[] | null, locale: string) {
  const metadata = messagingMetadata(locale)
  if (!metadata || !platforms) {
    return platforms
  }
  return platforms.map(platform => {
    if (!Object.hasOwn(metadata.descriptions, platform.id)) {
      return platform
    }
    return {
      ...platform,
      name: metadata.names[platform.id] ?? platform.name,
      description: metadata.descriptions[platform.id] ?? platform.description,
      env_vars: platform.env_vars.map(field => {
        const copy = metadata.fields[field.key]
        return copy ? { ...field, prompt: copy.label ?? field.prompt, description: copy.help } : field
      })
    }
  })
}

export function localizeCatalog(catalog: MessagingCatalogPlatform[], locale: string) {
  const metadata = messagingMetadata(locale)
  if (!metadata) {
    return catalog
  }
  return catalog.map(row => {
    if (row.badge !== 'official' || !Object.hasOwn(metadata.descriptions, row.name)) {
      return row
    }
    return { ...row, title: metadata.names[row.name] ?? row.title, summary: metadata.descriptions[row.name] }
  })
}
