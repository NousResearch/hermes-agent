/**
 * The profile operations that reach the gateway rather than the screen:
 * two-way avatar sync, duplicate, and delete.
 *
 * They sit below every surface because both the roster and the create dialog
 * drive them — the dialog deletes its own draft profile on cancel, the roster
 * deletes for real — and neither can own them without the other importing a
 * surface.
 */

import { forgetBotChatUnread, forgetSessionUnread, host, queryClient } from '@hermes/plugin-sdk'

import { isBackfilledFacePng } from './avatar-image'
import { $focusedBotOwner, $openBotChat, $selectedBot, clearSelectedRosterBot, focusedRosterOwner } from './bot-state'
import { ensureBotProfile } from './canonical-chat'
import {
  $botMeta,
  BOT_META_V1_KEY,
  botMetaKey,
  type BotMetaSnapshot,
  botMetaWriteAt,
  botRosterKey,
  botSelectionKey,
  commitBotMetaV2,
  isDefaultBot,
  mirrorOrbAppearanceToPortal,
  persistBotMetaSnapshot,
  ROSTER_KEY,
  saveBotMeta
} from './data'
import { reconcileTitle, replaysCachedMetadata } from './labels'
import { botUnreadConnection, botUnreadKey, botUnreadProfile, readyRemote, rosterWatermarks } from './remote-roster'
import { aliasMetaFor, botConnectionRoute, botRouteKey, requestForBot, resolveBotConnectionRoute } from './routing'
import { rpcMethodMissing } from './rpc-errors'
import { getPluginCtx } from './shared'
import type { BotMeta, ProfileRoute, RosterRow } from './types'

/** Passive read budget for a remote asset dial: the SDK's RPC timeout starts
 *  AFTER the dial, and a stuck machine must not park an avatar row in flight
 *  (mirrors remote-roster's READ_BUDGET_MS). */
const REMOTE_ASSET_BUDGET_MS = 2000

/** The connection whose Redesign avatar record this row owns. */
function mirrorConnectionId(bot: RosterRow): string | undefined {
  try {
    return botConnectionRoute(bot)?.connectionId || bot.connectionId || undefined
  } catch {
    return bot.connectionId || undefined
  }
}

const avatarFetchInflight = new Set<string>()
const avatarPushInflight = new Set<string>()
// Rows whose server avatar is only the plugin's own face raster: nothing to
// paint, so the roster must not re-fetch it on every tick.
const avatarFaceOnly = new Set<string>()
// A cache entry is not proof the asset still matches it: the same profile can
// be edited from another window (the Agents tab writes the asset directly), so
// the first roster tick of a session re-reads the asset once and replaces a
// stale data URL. Without this the roster reloads the pre-edit image forever.
const avatarValidated = new Set<string>()
// Rows whose backend has no asset RPC (an older remote gateway): asking again
// cannot succeed until the app restarts against an upgraded backend.
const avatarRpcMissing = new Set<string>()

/** Asset RPC for a row of the ACTIVE source's roster (#102978, #99336, #102913). These rows
 *  came back from the active gateway's own `profiles.list`, which reads every
 *  local profile's directory — `profiles.get_asset` / `set_asset` are the
 *  same directory reads, so the active gateway answers them with the row's
 *  backend name. Routing them through requestForBot instead dials the row's
 *  own (connectionId, profile) secondary, and on a local-primary desktop
 *  every roster row is source-scoped: the first roster paint after launch
 *  queued one pooled backend spawn per registered profile (60 profiles, 3
 *  slots → a queue that never drained). */
function requestAssetOnActiveSource<T>(bot: RosterRow, method: string, params: Record<string, unknown>) {
  const route = botConnectionRoute(bot)

  return host.request<T>(method, { ...params, name: route ? route.targetProfile || route.profile : bot.name })
}

/** Backfill: local meta has art the server lacks -> profiles.set_asset.
 *  Server-side avatars power the inter-agent notice pfp (core #85855) and
 *  cross-machine roster art, so local-only images are a bug, not a state. */
function pushLocalAvatars(roster: RosterRow[]) {
  for (const bot of roster) {
    const key = botMetaKey(bot)

    if (bot.has_avatar || avatarPushInflight.has(key)) {
      continue
    }

    const image = $botMeta.get()[key]?.image

    if (image && typeof image === 'string' && image.startsWith('data:')) {
      avatarPushInflight.add(key)

      const request = requestAssetOnActiveSource(bot, 'profiles.set_asset', {
        name: bot.name,
        asset: 'avatar',
        data: image
      })

      Promise.resolve(request)
        .then(() =>
          queryClient.invalidateQueries({
            queryKey: ['hermes-bots', 'roster']
          })
        )
        .catch(() => avatarPushInflight.delete(key))

      continue
    }

    // Vector shape/color face: no image exists anywhere — rasterize the
    // live SVG (tagged data-bot-face) to a PNG and push that, so the
    // inter-agent notices (core #85855/#85888) can show the real pfp.
    const svg = document.querySelector('svg[data-bot-face=' + JSON.stringify(bot.name) + ']')

    if (!svg) {
      continue
    }

    avatarPushInflight.add(key)
    rasterizeSvgToPng(svg, 160)
      .then(png =>
        png
          ? requestAssetOnActiveSource(bot, 'profiles.set_asset', {
              name: bot.name,
              asset: 'avatar',
              data: png
            }).then(() =>
              queryClient.invalidateQueries({
                queryKey: ['hermes-bots', 'roster']
              })
            )
          : Promise.reject(new Error('rasterize failed'))
      )
      .catch(() => avatarPushInflight.delete(key))
  }
}

/** Serialize an inline SVG and draw it to a canvas -> PNG data URL. */
function rasterizeSvgToPng(svgEl: Element, size: number): Promise<null | string> {
  return new Promise(resolve => {
    try {
      // `Node.cloneNode` is declared to return `Node`, which has no
      // setAttribute — the clone of an Element is always an Element.
      const clone = svgEl.cloneNode(true) as Element
      clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
      clone.setAttribute('width', String(size))
      clone.setAttribute('height', String(size))
      const markup = new XMLSerializer().serializeToString(clone)
      const url = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(markup)
      const img = new Image()

      img.onload = () => {
        try {
          const canvas = document.createElement('canvas')
          canvas.width = size
          canvas.height = size
          // A null 2d context throws here on purpose: the catch below resolves
          // null, which is the same "no raster" answer the caller expects.
          canvas.getContext('2d')!.drawImage(img, 0, 0, size, size)
          resolve(canvas.toDataURL('image/png'))
        } catch {
          resolve(null)
        }
      }

      img.onerror = () => resolve(null)
      img.src = url
    } catch {
      resolve(null)
    }
  })
}

/** `profiles.get_asset` reply for the `avatar` asset. */
interface ProfilesGetAssetResult {
  /** Data URL. */
  data?: string
  found?: boolean
}

/** Fetch server-side avatars for roster rows flagged has_avatar when the
 *  local cache doesn't already have an image for them. Fire-and-forget.
 *
 *  `roster` is the active source's rows: their assets are read through the
 *  active gateway (see `requestAssetOnActiveSource`), and local art missing
 *  there is pushed back. `remoteRoster` is the rows of OTHER connections: the
 *  active gateway cannot read their directories, so each asks its own backend,
 *  and nothing is ever pushed to it — a remote bot's look belongs to its own
 *  machine. */
export function pullServerAvatars(roster: RosterRow[], remoteRoster: RosterRow[] = []) {
  pushLocalAvatars(roster)
  pullAvatarRows(roster, requestAssetOnActiveSource)

  if (remoteRoster.length) {
    // One verified route per machine: two profiles of one connection share
    // the inventory socket the way hydrateRemoteRoster dials it, instead of
    // opening a per-profile secondary per photo.
    const machineRoutes = machineRouteIndex(remoteRoster)
    pullAvatarRows(remoteRoster, (bot, method, params) => requestAssetOnOwnSource(bot, method, params, machineRoutes))
  }
}

/** The connection's dialing route, by connectionId, from the rows handed in:
 *  ready rows only, preferring a host-scoped route (targetProfile 'default')
 *  that can answer for siblings by profile name — the same selection
 *  hydrateRemoteRoster makes for profiles.list. */
function machineRouteIndex(remoteRoster: RosterRow[]): Map<string, ProfileRoute> {
  const routes = new Map<string, ProfileRoute>()

  for (const row of remoteRoster) {
    if (!readyRemote(row) || !row.route) {
      continue
    }

    if (!routes.has(row.route.connectionId) || row.route.targetProfile === 'default') {
      routes.set(row.route.connectionId, row.route)
    }
  }

  return routes
}

/** Asset read for a row of another connection, addressed to its OWN machine
 *  over that connection's shared route. Passive lookup: the non-throwing
 *  resolver — an owner_removed row must not escape before the fetch promise's
 *  catch/finally handlers are installed, or the row stays in-flight forever.
 *  An unroutable row has no backend to ask: it answers "no asset". */
function requestAssetOnOwnSource<T>(
  bot: RosterRow,
  method: string,
  params: Record<string, unknown>,
  machineRoutes: Map<string, ProfileRoute>
): Promise<T> {
  if (typeof host.requestProfile !== 'function') {
    // Older desktop shells have no remote routes at all (see routing.ts).
    return Promise.resolve({ found: false } as T)
  }

  const rowRoute = resolveBotConnectionRoute(bot).route

  if (!rowRoute) {
    return Promise.resolve({ found: false } as T)
  }

  const route = machineRoutes.get(rowRoute.connectionId) || rowRoute
  // The asset lives under the row's BACKEND profile name: a configured alias
  // (profile 'moxie' -> targetProfile 'default') reads its target's art.
  const target = rowRoute.targetProfile || rowRoute.profile

  try {
    // The SDK's own timeout bounds the dial (readRemote's budget): a stuck
    // machine cannot park the row in flight past it.
    return Promise.resolve(host.requestProfile<T>(route, method, { ...params, name: target }, REMOTE_ASSET_BUDGET_MS))
  } catch (error) {
    return Promise.reject(error)
  }
}

type AssetRequest = (bot: RosterRow, method: string, params: Record<string, unknown>) => Promise<unknown>

function pullAvatarRows(roster: RosterRow[], request: AssetRequest) {
  for (const bot of roster) {
    const key = botMetaKey(bot)

    if (!bot.has_avatar || avatarFetchInflight.has(key) || avatarFaceOnly.has(key) || avatarRpcMissing.has(key)) {
      continue
    }

    // A cached data URL is only skipped once this session has confirmed it
    // still matches the asset — see `avatarValidated`.
    if ($botMeta.get()[key]?.image && avatarValidated.has(key)) {
      continue
    }

    avatarFetchInflight.add(key)

    const requestedAt = Date.now()

    const assetRequest = request(bot, 'profiles.get_asset', {
      name: bot.name,
      asset: 'avatar'
    }) as Promise<null | ProfilesGetAssetResult | undefined>

    assetRequest
      .then(res => {
        // A save that landed while this read was in flight is newer than its
        // answer: never put the old photo back. Any save stamps the fence (a
        // pin or rename too), so leave the row unread and ask again next pass.
        if ((botMetaWriteAt.get(key) || 0) >= requestedAt) {
          return
        }

        // A definitive answer — including "no asset" — is what closes this
        // row for the session; a transport failure must stay retryable.
        avatarValidated.add(key)

        if (res?.found && res.data) {
          const current = $botMeta.get()
          const mine = current[key] || {}

          // A 160px raster of the vector face is only for inter-agent
          // notices. Do not park it on the roster or the live face dies —
          // and remember the answer, or the empty image slot re-fetches the
          // same raster on every roster tick.
          if (isBackfilledFacePng(res.data) && mine.imageKind !== 'photo' && !mine.pet) {
            avatarFaceOnly.add(key)

            return
          }

          if (res.data !== mine.image) {
            $botMeta.set({
              ...current,
              [key]: {
                ...mine,
                image: res.data
              }
            })
            void persistBotMetaSnapshot($botMeta.get(), Boolean(bot.sourceScoped))
          }

          mirrorOrbAppearanceToPortal(bot.name, { image: res.data }, mirrorConnectionId(bot))
        }
      })
      .catch(error => {
        // A backend without the asset RPC (an older remote) will never have
        // one this session: settle the row instead of asking every tick.
        if (rpcMethodMissing(error)) {
          avatarRpcMissing.add(key)
        }
      })
      .finally(() => {
        avatarFetchInflight.delete(key)
      })
  }
}

/** The Bot Mode title a row's OWN backend reports: `''` when it reports none,
 *  undefined when the row cannot say (an older backend, an unenumerated
 *  source). Rich rows answer from ui_meta (CAS-era rows always carry
 *  `ui_meta_revisions`); thin rows from another connection carry `title`
 *  from that backend's `/api/profiles` `bot_title`. */
function serverReportedTitle(bot: RosterRow, server: BotMeta | null): string | undefined {
  if (server) {
    return String(server.title || '').trim()
  }

  if (Object.prototype.hasOwnProperty.call(bot, 'ui_meta_revisions')) {
    return ''
  }

  return typeof bot.title === 'string' ? bot.title.trim() : undefined
}

/** The record a server overlay starts from. A first record for a configured
 *  alias's row starts from the alias's record: botRosterMeta prefers the direct
 *  key once it exists, so a server-only record would hide the alias's look. */
function overlayBase<T extends BotMeta>(bot: RosterRow, key: string, meta: Record<string, T>): Partial<T> {
  return meta[key] || aliasMetaFor(bot, meta) || {}
}

interface ReconciledServerRow {
  key: string
  merged: BotMeta & { chat?: unknown; pet?: unknown }
  mine: Partial<BotMeta>
  server: BotMeta | null
}

/** Whether the row says its profile has no avatar. A thin row from another machine's inventory
 *  carries no `has_avatar` at all, and that silence is not an answer. */
function reportsNoAvatar(bot: RosterRow): boolean {
  return bot.remoteSource && typeof bot.has_avatar !== 'boolean' ? false : !bot.has_avatar
}

function reconcileRowImage(
  merged: BotMeta & { chat?: unknown; pet?: unknown },
  mine: Partial<BotMeta>,
  server: BotMeta | null,
  noAvatar: boolean
): void {
  if (server?.imageKind === 'shape' && noAvatar) {
    delete merged.image
  } else if (mine.image) {
    merged.image = mine.image
  }
}

// Deletion revisions remain on profiles.list until the next write. Replaying
// the same deletion must not erase a pin or section saved locally since then.
function dropDeletedRecordState(merged: BotMetaSnapshot[string], bot: RosterRow, server: BotMeta | null): void {
  const revision = Number(bot.ui_meta_revisions?.['hermes-bots'])
  if (server) {
    delete merged.localDeletionRevision
  } else if (revision > (merged.localDeletionRevision ?? 0)) {
    merged.localDeletionRevision = revision
    delete merged.pinned
    delete merged.sectionId
    delete merged.sectionName
  }
}

/** Fold one roster row's server metadata over its local record; null when the
 *  row cannot correct anything (retained/fenced/absent). */
function reconcileServerRow(
  bot: RosterRow,
  next: BotMetaSnapshot,
  fetchedAt: number
): null | ReconciledServerRow {
  // A row retained from an earlier paint (its source did not answer this
  // fetch) is as old as that paint: it cannot correct anything. Neither can a
  // sleeping or signed-out machine's row, which repeats its last answer.
  if (bot.retained || bot.sourceReachable === false || replaysCachedMetadata(bot)) {
    return null
  }

  const raw = bot.ui_meta?.['hermes-bots']
  const server = raw && typeof raw === 'object' ? raw : null
  const title = serverReportedTitle(bot, server)

  if (!server && title === undefined) {
    return null
  }

  const key = botMetaKey(bot)

  if (fetchedAt && fetchedAt < (botMetaWriteAt.get(key) || 0)) {
    return null
  }

  // A title alone only corrects an existing record. Minting one would shadow
  // a configured alias's appearance (botRosterMeta prefers the direct key),
  // and the row already carries its backend's title.
  if (!server && !next[key]) {
    return null
  }

  const mine = overlayBase(bot, key, next)
  const merged: BotMeta & { chat?: unknown; pet?: unknown } = { ...mine, ...server }

  // The name is the backend's: a local title it does not carry is stale or
  // another bot's (a restored record, a legacy name-keyed one), never this
  // bot's identity.
  if (bot.remoteSource) {
    reconcileTitle(merged, mine, title || '')
  } else if (title) {
    merged.title = title
  } else {
    delete merged.title
  }

  dropDeletedRecordState(merged, bot, server)
  reconcileRowImage(merged, mine, server, reportsNoAvatar(bot))
  // Legacy canonical-chat pointers (meta.chat) are dead: identity is the
  // profile's "Bot Chat" registry row, resolved by name. Drop the key on sight
  // so old ui_meta can never look meaningful again.
  delete merged.chat

  // Canonical multi-group metadata is authoritative for the compatibility
  // scalar too. A server-side `group: null` is represented by omission, so
  // retaining the local scalar would resurrect a membership that another
  // desktop just removed.
  if (
    Array.isArray(server?.groups) &&
    Object.prototype.hasOwnProperty.call(mine, 'group') &&
    !Object.prototype.hasOwnProperty.call(server, 'group')
  ) {
    delete merged.group
  }

  return { key, merged, mine, server }
}

/** Redesign reads its own mirror; feed it the server's appearance without ever
 *  clearing a local photo (no `image: null` here). */
function mirrorServerRowAppearance(bot: RosterRow, server: BotMeta, mine: Partial<BotMeta>): void {
  const appearance: Pick<BotMeta, 'color' | 'image' | 'shape'> = {}
  const serverColor = (server as Record<string, unknown>).color

  if (typeof serverColor === 'string') {
    appearance.color = serverColor
  } else if (serverColor === null) {
    appearance.color = ''
  }

  if (typeof server.shape === 'string') {
    appearance.shape = server.shape
  }

  if (server.imageKind === 'shape' && reportsNoAvatar(bot)) {
    appearance.image = null
  } else {
    const preservedImage =
      mine.image && !isBackfilledFacePng(mine.image)
        ? mine.image
        : typeof server.image === 'string' && !isBackfilledFacePng(server.image)
          ? server.image
          : undefined

    if (preservedImage) {
      appearance.image = preservedImage
    }
  }

  if (Object.keys(appearance).length > 0) {
    mirrorOrbAppearanceToPortal(bot.name, appearance, mirrorConnectionId(bot))
  }
}

/** Server ui_meta (per roster row) beats local storage for the compact
 *  fields it carries; local-only fields (avatar image data URL, extracted
 *  pet icon) are PRESERVED — the server copy never includes them, so a
 *  naive replace would wipe a just-saved image avatar on the next roster
 *  paint. When server bot metadata exists, an omitted chat is authoritative
 *  deletion; local still fills all gaps for older gateways with no metadata.
 *
 *  `fetchedAt` (the snapshot's issue time) fences the overlay: a bot whose
 *  local meta was written AFTER the snapshot was fetched is skipped — that
 *  snapshot's ui_meta predates the write, and spreading it back over local
 *  meta resurrects state the user just changed (a disbanded group's
 *  membership reappearing as an empty roster row, a rename reverting, an
 *  unpin undoing). The next roster fetch post-dates the write and overlays
 *  normally, so server truth still gets the last word. */
export function mergeServerMeta(roster: RosterRow[], fetchedAt = 0) {
  const local = $botMeta.get()
  let changed = false

  const next = {
    ...local
  }

  for (const bot of roster) {
    const reconciled = reconcileServerRow(bot, next, fetchedAt)

    if (!reconciled) {
      continue
    }

    const { key, merged, mine, server } = reconciled

    if (JSON.stringify(next[key] || null) === JSON.stringify(merged)) {
      continue
    }

    next[key] = merged
    changed = true

    // Only on an actual reconciliation, so the 5s roster poll cannot churn
    // the appearance atoms.
    if (server) {
      mirrorServerRowAppearance(bot, server, mine)
    }
  }

  if (changed) {
    $botMeta.set(next)

    // Persist server reconciliation so a relaunch cannot rehydrate stale
    // local fields that the server intentionally removed.
    try {
      persistBotMetaSnapshot(
        next,
        roster.some(bot => bot.sourceScoped)
      )
    } catch {
      /* storage unavailable — reconciliation lasts for this window only */
    }
  }
}

/** Clone a bot: profile (config/skills/SOUL/memory via clone_from) + look.
 *  Name is "<base>-2", "-3", … — first free slot against the live roster. */
export async function duplicateBot(source: RosterRow, roster: RosterRow[]) {
  const bot = await ensureBotProfile(source)
  const base = bot.name
  const ownerRoute = botConnectionRoute(bot)
  const ownerKey = ownerRoute ? botRouteKey(ownerRoute) : null
  let name = null

  for (let n = 2; n < 100; n++) {
    // Truncate the BASE, never the suffix — slicing the joined string chops
    // the "-2" off a max-length name and the candidate collides with the
    // base forever (#19).
    const suffix = `-${n}`
    const candidate = base.slice(0, 64 - suffix.length) + suffix

    if (
      !roster.some(
        // A truthy ownerKey is minted from ownerRoute, so the route is present
        // on every path that reads it — a correlation TS can't follow.
        b => b.name === candidate && (!ownerKey || botMetaKey(b)?.startsWith(`${ownerRoute!.connectionId}::`))
      )
    ) {
      name = candidate

      break
    }
  }

  if (!name) {
    throw new Error('No free name for the duplicate.')
  }

  await requestForBot(bot, 'profiles.create', {
    name,
    clone_from: base,
    description: bot.description || ''
  })

  // Prefs a deleted profile left under the copy's name must not become its.
  // Older builds without the door keep them, as before.
  if (typeof host.dropLeftoverProfilePrefs === 'function') {
    host.dropLeftoverProfilePrefs(name, ownerRoute?.connectionId)
  }

  // Same look: avatar shape/color/image and a "(copy)" title so the two
  // are tellable apart in the roster until the user renames. Do not copy
  // chat or created. Those belong to the original bot.
  const meta = $botMeta.get()[botMetaKey(bot)]

  if (meta) {
    const { chat, created, localClearedTitle, localDeletionRevision, ...look } = meta
    await saveBotMeta(
      {
        ...bot,
        name,
        targetProfile: name,
        route: ownerRoute ? { ...ownerRoute, profile: name, targetProfile: name } : undefined,
        sourceScoped: Boolean(ownerRoute),
        ui_meta: undefined,
        ui_meta_revisions: undefined
      },
      meta.title ? { ...look, title: `${meta.title} (copy)` } : look
    )
  }

  return name
}

/** `cli.exec` reply, as the legacy delete path reads it. */
interface CliExecResult {
  blocked?: boolean
  code?: number
  hint?: string
  output?: string
}

function forgetBotUnread(bot: RosterRow) {
  // The marker may be filed under either end of the compression lineage.
  const ids = [bot.canonical_session?.id, bot.canonical_session?.resolved_id]
  const profile = botUnreadProfile(bot)
  const connection = botUnreadConnection(bot)

  if (connection) {
    forgetBotChatUnread(profile, connection)
  }

  // Only the active gateway can own a raw live-edge marker.
  if (!bot.remoteSource) {
    forgetSessionUnread(ids, profile)
  }
}

/** Permanently delete a bot's Hermes profile, then remove plugin-local state
 * that would otherwise leave stale appearance/unread data behind.
 *
 * Prefer the SDK's `host.deleteProfile` when this Desktop build ships it: it
 * routes through the Electron-intercepted REST delete, which tears down the
 * bot's pool backend FIRST and routes the next request away from it. The
 * older `cli.exec` path bypasses that interception, so a backend that the
 * roster's hover pre-warm just woke (right-click hovers the row!) holds the
 * profile dir open — the CLI's rmtree races the live backend and the
 * renderer's socket reconnect respawns it mid-delete, resurrecting the
 * directory (hermes-agent#52279). That is the "can't delete a bot" error. */
export async function deleteBot(bot: RosterRow) {
  const route = botConnectionRoute(bot)

  if (isDefaultBot(bot) || String(route?.targetProfile || '').toLowerCase() === 'default') {
    throw new Error('The default profile cannot be deleted.')
  }

  if (typeof host.deleteProfile === 'function') {
    if (route) {
      await host.deleteProfile(route)
    } else {
      await host.deleteProfile(bot.name)
    }
  } else {
    // Older desktop without the SDK verb — source-scoped rows fail closed.
    if (route) {
      throw new Error('Source-scoped profile deletion requires host.deleteProfile.')
    }

    const result: CliExecResult = await host.request('cli.exec', {
      argv: ['profile', 'delete', bot.name, '--yes']
    })

    if (result?.blocked || result?.code !== 0) {
      throw new Error(result?.hint || result?.output || `Could not delete profile ${bot.name}.`)
    }
  }

  const meta = {
    ...$botMeta.get()
  }

  delete meta[botMetaKey(bot)]
  $botMeta.set(meta)

  try {
    if (route) {
      await commitBotMetaV2(getPluginCtx()?.storage, meta)
    } else {
      await Promise.resolve(getPluginCtx()?.storage?.set?.(BOT_META_V1_KEY, meta))
    }
  } catch {
    /* profile is deleted; stale local appearance is harmless if storage fails */
  }

  forgetBotUnread(bot)
  rosterWatermarks.delete(botUnreadKey(bot))
  avatarFetchInflight.delete(botMetaKey(bot))
  avatarFaceOnly.delete(botMetaKey(bot))
  avatarValidated.delete(botMetaKey(bot))
  avatarPushInflight.delete(botMetaKey(bot))

  if ($selectedBot.get() === botSelectionKey(bot)) {
    $selectedBot.set('default')
  }

  clearSelectedRosterBot(bot)

  if ($openBotChat.get()?.key === botRosterKey(bot)) {
    $openBotChat.set(null)
  }

  queryClient.invalidateQueries({
    queryKey: ROSTER_KEY
  })
  const activeOwner = focusedRosterOwner($focusedBotOwner.get?.())

  const deletedOwnerIsActive = route
    ? activeOwner?.connectionId === route.connectionId && activeOwner?.name === route.profile
    : activeOwner?.name === bot.name

  if (deletedOwnerIsActive && typeof host.newChat === 'function') {
    host.newChat('default')
  }
}
