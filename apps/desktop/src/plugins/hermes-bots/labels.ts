/**
 * The presentation leaves every Bot Mode surface reads: the name a row shows,
 * the flattened one-line preview beside it, and the slug that identifies a
 * workspace tile.
 *
 * They sit below the surfaces rather than inside any one of them — the roster,
 * the bot row and the group-chat room all render the same identity, and none
 * of them can own it without the others importing a sibling surface.
 */

import { aliasIdentityFor } from './routing'
import type { BotMeta, RosterRow } from './types'

const SCHEME = /^[a-z][a-z0-9+.-]*:\/\//i
const IPV4 = /^\d{1,3}(?:\.\d{1,3}){3}$/
const HOST_PORT = /^[^\s/:]+:\d{1,5}$/
const USER_HOST = /^[^\s]+@[^\s]+$/
const DOTTED_HOST = /^[^\s]+\.[^\s]+$/
const IPV6 = /^[0-9a-f:]+(?:%[0-9a-z._-]+)?$/i

/** Whether *label* is the name of a machine, not its generic title ("This device") or a raw
 *  address / host-derived label. Kept in the plugin (the plugin fence forbids `@/…` imports);
 *  the core's `@/lib/machine-label` is its twin for every non-plugin surface. */
export function isMachineDisplayName(label: null | string | undefined): boolean {
  const name = (label ?? '').trim()

  if (!name) {
    return false
  }

  const lowered = name.toLowerCase()

  if (
    lowered === 'this device' ||
    lowered === 'this computer' ||
    lowered === 'hermes host' ||
    lowered === 'hermes machine' ||
    lowered === 'local' ||
    lowered === 'localhost'
  ) {
    return false
  }

  if (SCHEME.test(name) || IPV4.test(name) || HOST_PORT.test(name) || USER_HOST.test(name) || DOTTED_HOST.test(name)) {
    return false
  }
  if (name.startsWith('[') && name.includes(']')) {
    return false
  }

  return !(IPV6.test(name) && name.includes(':'))
}

/** The machine a default row lives on, offered as a friendly @-name after every explicit name:
 *  an untitled `default` on the machine "Spark" answers to `@spark` too. Never "This device" or a
 *  raw address. */
export function defaultBotMachineName(bot: Partial<RosterRow> | null | undefined): null | string {
  return String(bot?.name || '')
    .trim()
    .toLowerCase() === 'default' && isMachineDisplayName(bot?.connectionLabel)
    ? (bot?.connectionLabel ?? null)
    : null
}

/** Whether a row repeats its source's last answer instead of a fresh one: a sleeping or
 *  signed-out machine stays listed with an error and the agents it last reported. */
export function replaysCachedMetadata(bot: Partial<RosterRow> | null | undefined): boolean {
  return Boolean(bot?.remoteSource && String(bot?.sourceError || '').trim())
}

// Record which value was cleared. An unrelated edit or a never-named
// profile must not shadow a name another client gives it later.
export function reconcileTitle(target: BotMeta, previous: BotMeta | undefined, title: string): void {
  const old = previous?.title?.trim() || previous?.localClearedTitle
  delete target.localClearedTitle
  if (title) {
    target.title = title
  } else {
    delete target.title
    if (old) {
      target.localClearedTitle = old
    }
  }
}

export function titleSource<T extends Partial<RosterRow>>(bot: T | null | undefined, held?: BotMeta | null): null | T {
  if (!bot || !held || !replaysCachedMetadata(bot)) {
    return bot ?? null
  }
  const name = String(bot.ui_meta?.['hermes-bots']?.title || bot.title || '').trim()

  return held.title || (name && held.localClearedTitle === name) ? null : bot
}

/** The Bot Mode title for a row: the one this window holds, else the row's own. */
export function heldOrRowTitle(bot: Partial<RosterRow>, held?: BotMeta | null): string {
  const own = titleSource(bot, held)

  return String(held?.title || own?.ui_meta?.['hermes-bots']?.title || own?.title || '').trim()
}

function explicitBotDisplayName(bot: Partial<RosterRow>, hasAlias: boolean): string {
  if (hasAlias || (bot?.display_name_from_machine && bot?.remoteSource)) {
    return ''
  }

  return typeof bot?.display_name === 'string' ? bot.display_name.trim() : ''
}

export function displayName(bot: Partial<RosterRow>, meta?: BotMeta | null): string {
  // A configured alias route claiming this row overrides source-derived
  // identity: the friendly alias name must survive hosted-session
  // activation and Cloud-only rosters (#89131).
  const alias = aliasIdentityFor(bot)

  // The Bot Mode title the row's own backend reports: rich rows carry it in
  // ui_meta, thin rows from another connection as `title` (bot_title). Same
  // rung as botFriendlyNames, so the row and its @handle name the same bot.
  const own = alias ? null : titleSource(bot, meta)
  const ownTitle = typeof own?.title === 'string' ? own.title : ''
  const backendTitle = String(own?.ui_meta?.['hermes-bots']?.title || ownTitle).trim()
  const explicitDisplayName = explicitBotDisplayName(bot, Boolean(alias))

  // An untitled "default" reads as the name of the machine its row lives on —
  // the active gateway's own included (a Webapp on "Spark" shows "Spark", as
  // the fleet's other machines do) — but only when that label is a real name,
  // never "This device" or a raw address, which would replace "Hermes" with
  // something no person named (community report, Aug 17 2026). Annotated
  // active rows carry sourceScoped too, so this keys off the label itself. A
  // name its own backend reports is a real name, never traded for a label.
  if (
    (bot.name || '').trim().toLowerCase() === 'default' &&
    isMachineDisplayName(bot.connectionLabel) &&
    !alias &&
    !meta?.title?.trim() &&
    !backendTitle &&
    !explicitDisplayName
  ) {
    return bot.connectionLabel!.trim()
  }

  if (meta?.title?.trim()) {
    return meta.title.trim()
  }

  if (backendTitle) {
    return backendTitle
  }

  // Core-profile display name (profile.yaml, set via `hermes profile rename
  // default <name>` or the dashboard) — the CLI-level equivalent of a Bot
  // Mode title. Rides the profiles.list row; presentation-only.
  if (explicitDisplayName) {
    return explicitDisplayName
  }

  // An untitled backend row claimed by an alias reads as the alias name —
  // never generic "Hermes" or a hostname-derived label.
  if (alias) {
    const raw = alias.name.replace(/[-_]+/g, ' ').trim()

    return raw.replace(/\b\w/g, ch => ch.toUpperCase())
  }

  // The primary profile is literally named "default" — as a bot identity
  // that reads like nobody bothered. Present it as Hermes (the agent it is)
  // unless the user gives it a real title.
  if ((bot.name || '').trim().toLowerCase() === 'default' && !own?.title) {
    return 'Hermes'
  }

  const raw = (own?.title || bot.name || '').replace(/[-_]+/g, ' ').trim()

  return raw.replace(/\b\w/g, ch => ch.toUpperCase())
}

export function slugify(value: string, max = 64) {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, max)
}

/** The profile id the backend accepts (`hermes_cli.profiles._PROFILE_ID_RE`
 *  is ASCII-only), derived from whatever the user typed as the bot's name.
 *  Accented Latin folds to its base letters (`Résumé` → `resume`); every other
 *  letter or digit becomes a deterministic `u<hex>` token per NFC code point —
 *  `小助手` → `u5c0f-u52a9-u624b`, `한글` → `ud55c-uae00` — so a CJK name no
 *  longer slugs to '' and leaves Create disabled (#96153). 7-bit ASCII names
 *  slug exactly as before; a name past the 64-char cap is cut at the last
 *  token boundary so no `u<hex>` token is split into a different code point. */
export function slugifyProfileName(value: string) {
  const folded = value
    .normalize('NFC')
    .replace(/[\p{L}\p{N}]/gu, ch => {
      const base = ch.normalize('NFKD').replace(/\p{M}+/gu, '')

      return /^[a-zA-Z0-9]+$/.test(base) ? base : `-u${ch.codePointAt(0)!.toString(16)}-`
    })
    .replace(/-+/g, '-')

  const slug = slugify(folded, Infinity)

  if (slug.length <= 64) {
    return slug
  }

  const cut = slug.slice(0, 64)
  const boundary = slug[64] === '-' ? 64 : cut.lastIndexOf('-')

  return (boundary > 0 ? cut.slice(0, boundary) : cut).replace(/-+$/, '')
}

/** Split the dialog's Name field into the backend id and the display title.
 *  A non-ASCII name cannot be the profile id, so the entered string survives
 *  as the title when the user left Title empty. */
export function botProfileIdentity(name: string, title: string) {
  const enteredName = name.trim()

  return {
    slug: slugifyProfileName(enteredName),
    title: title.trim() || (/[^\u0020-\u007e]/.test(enteredName) ? enteredName : '')
  }
}

/** Flatten markdown syntax out of a one-line roster preview so rows read
 *  like Discord's — no raw **bold**, `code`, > quotes, or [link](url)
 *  characters in the preview line. */
export function stripPreviewMarkdown(text: unknown) {
  return String(text || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`\n]*)`/g, '$1')
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/(\*\*|__)(.*?)\1/g, '$2')
    .replace(/(^|\s)[*_](\S(?:.*?\S)?)[*_](?=\s|$|[.,;:!?])/g, '$1$2')
    .replace(/~~(.*?)~~/g, '$1')
    .replace(/^\s{0,3}#{1,6}\s+/gm, '')
    .replace(/^\s{0,3}>\s?/gm, '')
    .replace(/\s+/g, ' ')
    .trim()
}
