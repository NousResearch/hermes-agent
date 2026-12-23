/**
 * Screen portal — the compact "this bot's computer" box in the classic
 * Sessions sidebar. The redesigned sidebar uses the Screen palette action.
 * One click opens the live Screen pane; the subtitle says whether the screen
 * is live and who holds it, so the user knows before opening whether they
 * are about to watch, take over, install or start.
 *
 * Reads the same per-bot cache the pane paints (`$screenState`) and refreshes
 * it once on mount so a bot the user never opened still shows real state.
 */

import { Codicon, host, useValue } from '@hermes/plugin-sdk'
import type { RpcEvent } from '@hermes/plugin-sdk'
import type { PaletteContribution, ProfileGroupRoute } from '@hermes/plugin-sdk'
import { useEffect, useMemo } from 'react'

import { $lastRoster, botSelectionKey } from './data'
import { type BotsText, botsText, useBots } from './i18n'
import { resolveBotConnectionRoute } from './routing'
import {
  botScreenRoute,
  type DisplayLease,
  displayRequest,
  type DisplayStatus,
  isDisplayUnavailable,
  isEventForBotScreen,
  isEventFromBotConnection,
  isManagedBackend,
  isStatusEventForBotScreen,
  leaseHeldBy,
  type ScreenViewer,
  tryRetainBotScreen
} from './screen-connection'
import { openBotScreen } from './screen-open'
import {
  $screenState,
  beginScreenStatusRequest,
  isCurrentScreenStatusRequest,
  screenStateFor,
  setScreenLease,
  setScreenStatus,
  setScreenUnavailable
} from './screen-state'
import type { RosterRow } from './types'

export type PortalTone = 'live' | 'human' | 'other' | 'off' | 'missing' | 'unsupported' | 'unavailable' | 'unknown'

/** Pure: map cached status + lease (+ this window's minted viewer, if attached) to what the portal says. */
export function portalTone(
  status: DisplayStatus | null,
  lease: DisplayLease | null,
  viewer: ScreenViewer | null = null,
  unavailable = false
): PortalTone {
  if (unavailable) {
    return 'unavailable'
  }

  if (!status) {
    return 'unknown'
  }

  if (!status.supported) {
    return 'unsupported'
  }

  if (!status.installed) {
    return 'missing'
  }

  if (!status.running) {
    return 'off'
  }

  if (lease?.holder === 'human') {
    return leaseHeldBy(lease, viewer) ? 'human' : 'other'
  }

  return 'live'
}

const TONE_ICON: Record<PortalTone, string> = {
  live: 'device-desktop',
  human: 'record-keys',
  other: 'eye',
  off: 'debug-stop',
  missing: 'cloud-download',
  unsupported: 'circle-slash',
  unavailable: 'circle-slash',
  unknown: 'device-desktop'
}

const TONE_DOT: Record<PortalTone, string> = {
  live: 'bg-ds-success',
  human: 'bg-ds-danger',
  other: 'bg-ds-warning',
  off: 'bg-(--ui-text-quaternary)',
  missing: 'bg-(--ui-text-quaternary)',
  unsupported: 'bg-(--ui-text-quaternary)',
  unavailable: 'bg-(--ui-text-quaternary)',
  unknown: 'bg-(--ui-text-quaternary)'
}

/** Where a screen stands, in words: the long phrase a surface with room says, and for a running
 *  screen the short word for who holds it. None where the state is not one a surface names.
 *  The redesign's surfaces read this; ScreenPortal and ScreenHero keep the maps they had on main
 *  until they can take it. */
export function screenTonePhrase(t: BotsText, tone: PortalTone): { phrase?: string; holder?: string } {
  const phrases: Partial<Record<PortalTone, { phrase: string; holder?: string }>> = {
    live: { phrase: t.screen.portalWatching, holder: t.screen.holderAgent },
    human: { phrase: t.screen.portalYouControl, holder: t.screen.holderYou },
    other: { phrase: t.screen.portalOtherControls, holder: t.screen.holderViewer },
    off: { phrase: t.screen.portalStopped },
    missing: { phrase: t.screen.portalNotInstalled },
    unknown: { phrase: t.screen.heroConnecting }
  }

  return phrases[tone] ?? {}
}

const SCREEN_STATUS_RETRY_DELAYS_MS = [1_000, 2_000, 4_000, 8_000, 15_000, 30_000] as const
const SCREEN_READY_WAKE_COOLDOWN_MS = 5_000

interface ScreenPortalWatch {
  bot: RosterRow
  disposed: boolean
  inFlight: boolean
  lastReadyWakeAt: number
  lastStatus: DisplayStatus | null
  offEvents: Array<() => void>
  offState: () => void
  readyWhileRetaining: boolean
  refCount: number
  retaining: boolean
  retentionRelease: (() => void) | null
  retentionRetryIndex: number
  retentionRetryTimer: ReturnType<typeof setTimeout> | null
  retryIndex: number
  retryTimer: ReturnType<typeof setTimeout> | null
}

const activeScreenWatches = new Map<string, ScreenPortalWatch>()

function screenTargetKey(bot: RosterRow): string | null {
  const route = botScreenRoute(bot)

  if (route === null) {
    return null
  }

  const routeKey =
    typeof route === 'string'
      ? `bare:${route}`
      : `route:${route.connectionId}::${route.mode}::${route.profile}::${route.targetProfile}`

  return `${botSelectionKey(bot)}\u0000${routeKey}`
}

function clearWatchRetry(watch: ScreenPortalWatch): void {
  if (watch.retryTimer !== null) {
    clearTimeout(watch.retryTimer)
    watch.retryTimer = null
  }
}

function clearWatchRetentionRetry(watch: ScreenPortalWatch): void {
  if (watch.retentionRetryTimer !== null) {
    clearTimeout(watch.retentionRetryTimer)
    watch.retentionRetryTimer = null
  }
}

function releaseWatchRetention(watch: ScreenPortalWatch): void {
  watch.readyWhileRetaining = false
  watch.retentionRetryIndex = 0
  clearWatchRetentionRetry(watch)
  const release = watch.retentionRelease
  watch.retentionRelease = null
  release?.()
}

function scheduleWatchRetry(watch: ScreenPortalWatch): void {
  if (watch.disposed || watch.retryTimer !== null || watch.retryIndex >= SCREEN_STATUS_RETRY_DELAYS_MS.length) {
    return
  }

  const delayMs = SCREEN_STATUS_RETRY_DELAYS_MS[watch.retryIndex]
  watch.retryIndex += 1
  watch.retryTimer = setTimeout(() => {
    watch.retryTimer = null
    probeWatchStatus(watch)
  }, delayMs)
}

function ensureWatchRetention(watch: ScreenPortalWatch, refreshAfterRetain = false): void {
  if (watch.disposed || watch.retaining || watch.retentionRelease !== null) {
    return
  }

  watch.retaining = true
  watch.readyWhileRetaining = refreshAfterRetain

  void tryRetainBotScreen(watch.bot).then(release => {
    watch.retaining = false

    const running = Boolean(screenStateFor($screenState.get(), watch.bot)?.status?.running)

    if (watch.disposed || !running) {
      release?.()
      watch.readyWhileRetaining = false

      return
    }

    watch.retentionRelease = release

    if (release && watch.readyWhileRetaining) {
      watch.readyWhileRetaining = false
      probeWatchStatus(watch)
    } else {
      watch.readyWhileRetaining = false

      if (!release) {
        scheduleWatchRetentionRetry(watch)
      }
    }
  })
}

/** A refused lease leaves a live screen with no socket to carry its pushes or a later `gateway.ready`,
 *  so retry it on the status backoff and catch up on status once it holds. Stopping, going unavailable
 *  and unmounting all cancel the retry and reset its budget in releaseWatchRetention. */
function scheduleWatchRetentionRetry(watch: ScreenPortalWatch): void {
  if (watch.retentionRetryTimer !== null || watch.retentionRetryIndex >= SCREEN_STATUS_RETRY_DELAYS_MS.length) {
    return
  }

  const delayMs = SCREEN_STATUS_RETRY_DELAYS_MS[watch.retentionRetryIndex]
  watch.retentionRetryIndex += 1
  watch.retentionRetryTimer = setTimeout(() => {
    watch.retentionRetryTimer = null
    ensureWatchRetention(watch, true)
  }, delayMs)
}

const MAX_CONCURRENT_SCREEN_PROBES = 2
let activeScreenProbes = 0
const queuedScreenProbes: ScreenPortalWatch[] = []

function drainScreenProbeQueue(): void {
  while (activeScreenProbes < MAX_CONCURRENT_SCREEN_PROBES && queuedScreenProbes.length > 0) {
    const next = queuedScreenProbes.shift()!

    if (next.disposed || next.inFlight) {
      continue
    }

    runWatchStatusProbe(next)
  }
}

function runWatchStatusProbe(watch: ScreenPortalWatch): void {
  const current = screenStateFor($screenState.get(), watch.bot)

  if (current?.unavailable || botScreenRoute(watch.bot) === null) {
    return
  }

  clearWatchRetry(watch)
  watch.inFlight = true
  activeScreenProbes += 1
  const before = current?.status ?? null
  const request = beginScreenStatusRequest(watch.bot)

  void displayRequest<DisplayStatus>(watch.bot, 'display.status')
    .then(next => {
      watch.inFlight = false
      activeScreenProbes = Math.max(0, activeScreenProbes - 1)
      drainScreenProbeQueue()

      if (watch.disposed) {
        return
      }

      // Only an accepted answer resets the backoff; a dropped one backs off like a failure.
      if (isCurrentScreenStatusRequest(watch.bot, request)) {
        watch.retryIndex = 0
        watch.lastReadyWakeAt = Number.NEGATIVE_INFINITY
        setScreenStatus(watch.bot, next, request)
      } else {
        retryUnlessSettled(watch, before)
      }
    })
    .catch((error: unknown) => {
      watch.inFlight = false
      activeScreenProbes = Math.max(0, activeScreenProbes - 1)
      drainScreenProbeQueue()

      if (watch.disposed) {
        return
      }

      if (isDisplayUnavailable(error) && isCurrentScreenStatusRequest(watch.bot, request)) {
        setScreenUnavailable(watch.bot, request)

        return
      }

      retryUnlessSettled(watch, before)
    })
}

function probeWatchStatus(watch: ScreenPortalWatch): void {
  if (watch.disposed || watch.inFlight) {
    return
  }

  const current = screenStateFor($screenState.get(), watch.bot)

  if (current?.unavailable || botScreenRoute(watch.bot) === null) {
    return
  }

  if (activeScreenProbes >= MAX_CONCURRENT_SCREEN_PROBES) {
    if (!queuedScreenProbes.includes(watch)) {
      queuedScreenProbes.push(watch)
    }

    return
  }

  runWatchStatusProbe(watch)
}

/** A probe that saved nothing (it failed, or a newer request's token dropped its reply) retries unless
 *  a newer status settled the screen since it began. A newer request is not an answer: the pane's
 *  refresh can fail too, and when it does save, that write cancels this retry. Probes only start with
 *  no status or a running one, and a retry skips a screen that went unavailable meanwhile. */
function retryUnlessSettled(watch: ScreenPortalWatch, before: DisplayStatus | null): void {
  if ((screenStateFor($screenState.get(), watch.bot)?.status ?? null) === before) {
    scheduleWatchRetry(watch)
  }
}

function syncWatchFromStore(watch: ScreenPortalWatch): void {
  if (watch.disposed) {
    return
  }

  const state = screenStateFor($screenState.get(), watch.bot)
  const status = state?.status ?? null

  if (state?.unavailable) {
    watch.lastStatus = null
    watch.retryIndex = 0
    clearWatchRetry(watch)
    releaseWatchRetention(watch)

    return
  }

  const wasRunning = Boolean(watch.lastStatus?.running)

  if (status !== watch.lastStatus) {
    watch.lastStatus = status

    if (status) {
      watch.retryIndex = 0
      clearWatchRetry(watch)
    }
  }

  // Only entering the running state dials a lease. A refused one is left to its own retry and to
  // gateway.ready, which both catch up on status: a later snapshot of a screen that kept running,
  // another bot's write or a lease event is no reason to dial again, and a dial from here would skip
  // that catch-up.
  if (!status?.running) {
    releaseWatchRetention(watch)
  } else if (!wasRunning) {
    ensureWatchRetention(watch)
  }

  if (!status && !watch.inFlight && watch.retryTimer === null && watch.retryIndex === 0) {
    probeWatchStatus(watch)
  }
}

function handleWatchGatewayReady(watch: ScreenPortalWatch, event: RpcEvent): void {
  if (watch.disposed || !isEventFromBotConnection(watch.bot, event)) {
    return
  }

  const state = screenStateFor($screenState.get(), watch.bot)

  if (state?.unavailable) {
    return
  }

  if (watch.retaining) {
    watch.readyWhileRetaining = true

    return
  }

  if (watch.inFlight) {
    return
  }

  if (!state?.status) {
    const now = Date.now()

    if (now - watch.lastReadyWakeAt < SCREEN_READY_WAKE_COOLDOWN_MS) {
      return
    }

    watch.lastReadyWakeAt = now
    watch.retryIndex = 0
    clearWatchRetry(watch)
    probeWatchStatus(watch)

    return
  }

  if (state.status.running) {
    if (watch.retryIndex > 0) {
      const now = Date.now()

      if (now - watch.lastReadyWakeAt < SCREEN_READY_WAKE_COOLDOWN_MS) {
        return
      }

      watch.lastReadyWakeAt = now
      watch.retryIndex = 0
      clearWatchRetry(watch)
    }

    if (watch.retentionRelease === null && typeof host.retainProfile === 'function') {
      ensureWatchRetention(watch, true)

      return
    }

    probeWatchStatus(watch)
  }
}

function createScreenPortalWatch(bot: RosterRow): ScreenPortalWatch {
  // The first sync sees a cached running status as entering running, so that screen gets its lease.
  const watch: ScreenPortalWatch = {
    bot,
    disposed: false,
    inFlight: false,
    lastReadyWakeAt: Number.NEGATIVE_INFINITY,
    lastStatus: null,
    offEvents: [],
    offState: () => undefined,
    readyWhileRetaining: false,
    refCount: 0,
    retaining: false,
    retentionRelease: null,
    retentionRetryIndex: 0,
    retentionRetryTimer: null,
    retryIndex: 0,
    retryTimer: null
  }

  const currentProfileKey = () => screenStateFor($screenState.get(), watch.bot)?.status?.profile_key

  watch.offEvents = [
    host.onEvent('display.lease', (event: RpcEvent) => {
      const payload = event.payload as { profile_key?: string; lease?: DisplayLease } | undefined

      if (payload?.lease && isEventForBotScreen(watch.bot, event, currentProfileKey())) {
        setScreenLease(watch.bot, payload.lease)
      }
    }),
    host.onEvent('display.status', (event: RpcEvent) => {
      const payload = event.payload as DisplayStatus | undefined

      if (payload?.profile_key && isStatusEventForBotScreen(watch.bot, event, currentProfileKey())) {
        setScreenStatus(watch.bot, payload)
      }
    }),
    host.onEvent('gateway.ready', (event: RpcEvent) => {
      handleWatchGatewayReady(watch, event)
    })
  ]

  watch.offState = $screenState.listen(() => syncWatchFromStore(watch))

  return watch
}

function acquireScreenPortalWatch(key: string, bot: RosterRow): () => void {
  let watch = activeScreenWatches.get(key)
  const created = !watch

  if (!watch) {
    watch = createScreenPortalWatch(bot)
    activeScreenWatches.set(key, watch)
  }

  watch.refCount += 1

  if (created) {
    syncWatchFromStore(watch)
  }

  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    watch.refCount -= 1

    if (watch.refCount > 0) {
      return
    }

    watch.disposed = true
    const queuedIdx = queuedScreenProbes.indexOf(watch)

    if (queuedIdx >= 0) {
      queuedScreenProbes.splice(queuedIdx, 1)
    }

    clearWatchRetry(watch)
    releaseWatchRetention(watch)
    watch.offState()

    for (const off of watch.offEvents) {
      off?.()
    }

    if (activeScreenWatches.get(key) === watch) {
      activeScreenWatches.delete(key)
    }
  }
}

function useStableScreenWatchBot(bot: RosterRow): RosterRow {
  const name = bot.name
  const sourceScoped = Boolean(bot.sourceScoped)
  const remoteSource = Boolean(bot.remoteSource)
  const connectionId = bot.connectionId
  const localKind = bot.connectionKind === 'local'
  const targetProfile = bot.targetProfile
  const routeConnectionId = bot.route?.connectionId
  const routeMode = bot.route?.mode
  const routeProfile = bot.route?.profile
  const routeTargetProfile = bot.route?.targetProfile

  return useMemo(() => {
    const route =
      routeConnectionId !== undefined && routeMode !== undefined && routeProfile !== undefined
        ? {
            connectionId: routeConnectionId,
            mode: routeMode,
            profile: routeProfile,
            targetProfile: routeTargetProfile ?? routeProfile
          }
        : undefined

    return {
      name,
      ...(sourceScoped ? { sourceScoped: true } : {}),
      ...(remoteSource ? { remoteSource: true } : {}),
      ...(connectionId !== undefined ? { connectionId } : {}),
      ...(connectionId !== undefined ? { connectionKind: localKind ? 'local' : 'remote' } : {}),
      ...(targetProfile !== undefined ? { targetProfile } : {}),
      ...(route ? { route } : {})
    } as RosterRow
  }, [
    connectionId,
    localKind,
    name,
    remoteSource,
    routeConnectionId,
    routeMode,
    routeProfile,
    routeTargetProfile,
    sourceScoped,
    targetProfile
  ])
}

export function useScreenPortalState(bot: RosterRow) {
  const all = useValue($screenState)
  const state = screenStateFor(all, bot)
  const status = state?.status ?? null
  const watchBot = useStableScreenWatchBot(bot)

  useEffect(() => {
    const key = screenTargetKey(watchBot)

    if (!key) {
      return
    }

    return acquireScreenPortalWatch(key, watchBot)
  }, [watchBot])

  return {
    status,
    lease: state?.lease ?? null,
    tone: portalTone(status, state?.lease ?? null, state?.viewer ?? null, state?.unavailable)
  }
}

export function ScreenPortal({ bot }: { bot: RosterRow }) {
  const t = useBots()
  const { status, tone } = useScreenPortalState(bot)

  const subtitle = {
    live: t.screen.portalWatching,
    human: t.screen.portalYouControl,
    other: t.screen.portalOtherControls,
    off: t.screen.portalStopped,
    missing: t.screen.portalNotInstalled,
    unsupported: t.screen.portalUnsupported,
    unavailable: isManagedBackend(bot) ? t.screen.portalUnavailableManaged : t.screen.portalUnavailable,
    unknown: status?.display ?? ''
  }[tone]

  // Nothing to offer for a screen that cannot exist: the sidebar row simply disappears.
  if (tone === 'unsupported' || tone === 'unavailable') {
    return null
  }

  return (
    <button
      aria-label={`${t.screen.portalTitle}: ${subtitle}`}
      className="group flex w-full items-center gap-2 rounded-md border border-(--ui-stroke-secondary) bg-(--chrome-action-hover)/40 px-2 py-1.5 text-left transition-colors hover:bg-(--chrome-action-hover)"
      onClick={() => openBotScreen(bot, null)}
      type="button"
    >
      <span className="relative grid size-7 shrink-0 place-items-center rounded bg-black/70 text-white/90">
        <Codicon name={TONE_ICON[tone]} />
        <span
          className={`absolute -right-0.5 -top-0.5 size-2 rounded-full ring-2 ring-(--ui-bg-primary) ${TONE_DOT[tone]}`}
        />
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-xs font-medium">{t.screen.portalTitle}</span>
        {subtitle ? <span className="block truncate text-[0.65rem] text-(--ui-text-tertiary)">{subtitle}</span> : null}
      </span>
      <span className="flex shrink-0 items-center gap-1 text-[0.65rem] text-(--ui-text-tertiary) opacity-0 transition-opacity group-hover:opacity-100">
        {t.screen.portalOpen} <Codicon name="arrow-right" />
      </span>
    </button>
  )
}

type BotRoute = NonNullable<ReturnType<typeof resolveBotConnectionRoute>['route']>

/** A classic sidebar group names its profile as the roster does. */
const namesProfile = (route: BotRoute, profile: string) => route.profile === profile

/** The focused chat's owner may name the profile an alias serves from. */
const servesProfile = (route: BotRoute, profile: string) => route.profile === profile || route.targetProfile === profile

/** The roster row that owns a route's Screen, or a scoped row synthesized for it. */
export function screenBotForRoute(
  { connectionId, profile }: ProfileGroupRoute,
  roster: RosterRow[],
  matches: (route: BotRoute, profile: string) => boolean
): RosterRow {
  return (
    roster.find(row => {
      const resolved = resolveBotConnectionRoute(row)

      return resolved.route
        ? matches(resolved.route, profile) && resolved.route.connectionId === (connectionId ?? 'local')
        : row.name === profile && connectionId === null
    }) ??
    (connectionId
      ? ({
          name: profile,
          sourceScoped: true,
          connectionId,
          connectionKind: connectionId === 'local' ? 'local' : 'remote'
        } as RosterRow)
      : ({ name: profile } as RosterRow))
  )
}

/** The row a route's Screen is opened and described by where the route may name a profile an alias
 *  serves (the redesign's doors): the profile's own row, else the alias that serves it, else a
 *  scoped row made up for it. Own row first, so every door reaches one bot, and one Screen tab. */
export function screenBotOwnFirst(route: ProfileGroupRoute, roster: RosterRow[]): RosterRow {
  const own = screenBotForRoute(route, roster, namesProfile)

  return roster.includes(own) ? own : screenBotForRoute(route, roster, servesProfile)
}

/** Explicit tool access follows the focused chat's complete owner, never the live socket alone. */
export function profileScreenCommand(route: ProfileGroupRoute): Omit<PaletteContribution, 'id'> {
  return {
    label: botsText().screen.menu,
    keywords: ['screen', 'computer', 'display', 'desktop'],
    detail: () => {
      const bot = screenBotOwnFirst(route, $lastRoster.get())
      const connectionId = route.connectionId ?? 'local'
      // A cold roster has no label for another machine; its id is then the only name there is.
      const machine = bot.connectionLabel || (connectionId === 'local' ? botsText().bot.thisDevice : connectionId)

      return `${route.profile} · ${machine}`
    },
    run: async () => {
      const bot = screenBotOwnFirst(route, $lastRoster.get())

      const target = (await host.profileRoutes()).find(candidate =>
        candidate.connectionId === (route.connectionId ?? 'local') && candidate.profile === route.profile
      )

      openBotScreen(target ? { ...bot, targetProfile: target.targetProfile || target.profile } : bot, null)
    }
  }
}

/** A filtered-out profile still gets a scoped row: Screen only needs a routable owner. */
export function ProfileGroupScreenPortal({ route }: { route: ProfileGroupRoute }) {
  const roster = useValue($lastRoster)
  const { connectionId, profile } = route

  // Keep effects stable when a parent re-renders a synthesized, non-roster owner.
  const bot = useMemo(
    () => screenBotForRoute({ connectionId, profile }, roster, namesProfile),
    [connectionId, profile, roster]
  )

  return <ScreenPortal bot={bot} />
}
