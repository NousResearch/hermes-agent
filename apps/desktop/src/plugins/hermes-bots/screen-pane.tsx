/**
 * Bot Screen pane — live view of a bot's headless desktop with Take over / Hand back.
 *
 * State authority: the BACKEND owns runtime + lease (`display.status`, pushed
 * as `display.lease` events); this pane paints a cache of it. The RFB stream
 * is a sibling WebSocket handed to noVNC's RFB; `viewOnly` here is UX only —
 * the gateway drops input from anyone but the lease holder.
 *
 * Every attach spends a single-use ticket, so a lease flip that the bridge
 * answers with close 4000 (`control-taken`) re-attaches in watch mode on a
 * fresh ticket under a brief caption; a bridge that keeps evicting fresh
 * attaches is bounded to a few rapid retries before the error state.
 */

import {
  Button,
  Codicon,
  EmptyState,
  GlyphSpinner,
  host,
  onBrowserZoomSettled,
  Tip,
  useValue
} from '@hermes/plugin-sdk'
import type { RpcEvent } from '@hermes/plugin-sdk'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useBots } from './i18n'
import {
  type DisplayLease,
  type DisplayObserveResult,
  displayRequest,
  type DisplayStatus,
  isDisplayUnavailable,
  isEventForBotScreen,
  isManagedBackend,
  leaseHeldBy,
  resolveScreenWsUrl,
  retainBotScreen,
  viewerHash
} from './screen-connection'
import { ScreenNotInstalled } from './screen-install'
import { bindPhoneKeyboard } from './screen-keyboard'
import {
  $screenState,
  beginScreenStatusRequest,
  screenStateFor,
  setScreenLease,
  setScreenStatus,
  setScreenUnavailable,
  setScreenViewer
} from './screen-state'
import { bindTouchpad } from './screen-touchpad'
import type { RosterRow } from './types'

type RfbLike = {
  viewOnly: boolean
  scaleViewport: boolean
  resizeSession: boolean
  focusOnClick: boolean
  showDotCursor: boolean
  background: string
  qualityLevel: number
  addEventListener: (type: string, handler: (event: { detail?: { clean?: boolean; reason?: string } }) => void) => void
  disconnect: () => void
  focus: () => void
  clipboardPasteFrom: (text: string) => void
  sendKey: (keysym: number, code: null | string, down?: boolean) => void
}

/** The phone keyboard and touchpad controls are offered on touch-capable devices only. */
function hasTouchInput(): boolean {
  return typeof navigator !== 'undefined' && (navigator.maxTouchPoints ?? 0) > 0
}

const TOUCHPAD_PREF_KEY = 'hermes.botScreen.touchpad'

function readTouchpadPref(): boolean {
  try {
    return globalThis.localStorage?.getItem(TOUCHPAD_PREF_KEY) === '1'
  } catch {
    return false // storage blocked: touchpad mode starts off
  }
}

function writeTouchpadPref(on: boolean): void {
  try {
    globalThis.localStorage?.setItem(TOUCHPAD_PREF_KEY, on ? '1' : '0')
  } catch {
    // storage blocked: the choice lasts until the pane closes
  }
}

type ConnState = 'idle' | 'attaching' | 'live' | 'error'

/** Bridge close code when another viewer took the lease (mirrors tui_gateway display bridge). */
const CLOSE_CONTROL_TAKEN = 4000
/** Evictions arriving this soon after dialing count toward the loop budget; slower ones reset it. */
const EVICTION_LOOP_WINDOW_MS = 10_000
const MAX_RAPID_EVICTIONS = 3
/** Mirrors bots/desktop/rfb_filter.py's _MAX_CUT_TEXT: the bridge closes the display
 *  socket on any ClientCutText over this, so an oversized paste must never reach the client. */
const MAX_PASTE_CUT_TEXT = 256 * 1024

async function loadRfb(): Promise<
  new (target: HTMLElement, socket: WebSocket, options?: Record<string, unknown>) => RfbLike
> {
  const mod = (await import('@novnc/novnc')) as unknown as { default: new (...args: never[]) => RfbLike }

  return mod.default as unknown as new (
    target: HTMLElement,
    socket: WebSocket,
    options?: Record<string, unknown>
  ) => RfbLike
}

function markFallbackCursorCanvas(priorBodyChildren: ReadonlySet<Element>): void {
  for (const child of Array.from(document.body.children)) {
    if (
      !priorBodyChildren.has(child) &&
      child.tagName === 'CANVAS' &&
      child instanceof HTMLElement &&
      child.style.position === 'fixed' &&
      child.style.zIndex === '65535' &&
      child.style.pointerEvents === 'none'
    ) {
      child.setAttribute('data-remote-screen-cursor', '')
    }
  }
}

function bindClientDomHooks(
  client: RfbLike,
  pasteTarget: HTMLElement,
  priorBodyChildren: ReadonlySet<Element> | null,
  isCurrent: () => boolean
): () => void {
  if (priorBodyChildren) {
    // noVNC appends its touch fallback cursor straight to document.body, outside [data-remote-screen].
    markFallbackCursorCanvas(priorBodyChildren)
  }

  const handlePaste = (event: ClipboardEvent) => {
    if (client.viewOnly) {
      return
    }

    const text = event.clipboardData?.getData('text')

    if (text && text.length <= MAX_PASTE_CUT_TEXT) {
      event.preventDefault()
      client.clipboardPasteFrom(text)
    }
  }

  pasteTarget.addEventListener('paste', handlePaste)
  const offZoom = priorBodyChildren
    ? onBrowserZoomSettled(() => {
        if (isCurrent()) {
          client.scaleViewport = true
        }
      })
    : null

  return () => {
    pasteTarget.removeEventListener('paste', handlePaste)
    offZoom?.()
  }
}

/** The viewer hashes its lease id with crypto.subtle and noVNC needs a secure context: over plain
 *  HTTP from another machine there is neither, so the pane says why instead of a stream. */
function ScreenNeedsHttps({ label }: { label: string }) {
  return globalThis.crypto?.subtle ? null : (
    <div className="absolute inset-0 grid place-items-center p-6 text-center text-xs text-white/70">{label}</div>
  )
}

function ScreenHolderBadge({
  humanOther,
  iHold,
  labels
}: {
  humanOther: boolean
  iHold: boolean
  labels: { agentControls: string; otherControls: string; youControl: string }
}) {
  if (iHold) {
    return (
      <span
        className="rounded bg-ds-danger/15 px-2 py-0.5 font-medium text-ds-danger"
        data-slot="bot-screen-badge"
        data-tone="human"
      >
        {labels.youControl}
      </span>
    )
  }

  return (
    <span
      className="rounded bg-muted px-2 py-0.5 text-muted-foreground"
      data-slot="bot-screen-badge"
      data-tone={humanOther ? 'other' : 'agent'}
    >
      {humanOther ? labels.otherControls : labels.agentControls}
    </span>
  )
}

export function BotScreenPane({ bot }: { bot: RosterRow }) {
  const t = useBots()
  const screen = useValue($screenState)
  const state = screenStateFor(screen, bot)
  const status = state?.status ?? null
  const lease = state?.lease ?? status?.lease ?? null
  // The server mints this window's viewer id per attach (`display.observe`); the lease
  // names its holder by hash, so a reload can never inherit a stale holder's authority.
  const viewer = state?.viewer ?? null
  const iHold = leaseHeldBy(lease, viewer)

  const canvasHost = useRef<HTMLDivElement | null>(null)
  const rfb = useRef<RfbLike | null>(null)
  const socket = useRef<WebSocket | null>(null)
  // Pins the bot's pooled gateway socket for the attach lifetime so display.lease
  // events keep arriving for an inactive registry-routed bot.
  const retention = useRef<(() => void) | null>(null)
  // Removes the current attach's DOM listeners (paste + zoom settle); torn down on every detach/disconnect.
  const domCleanup = useRef<(() => void) | null>(null)
  const [conn, setConn] = useState<ConnState>('idle')
  const [error, setError] = useState<null | string>(null)
  const [busy, setBusy] = useState(false)
  // Caption after a 4000 eviction; cleared once the watch-mode re-attach paints live frames.
  const [evicted, setEvicted] = useState(false)
  const attachGeneration = useRef(0)
  const dialedAt = useRef(0)
  const rapidEvictions = useRef(0)
  // Touch devices: the hidden textarea the Keyboard button focuses, and touchpad mode (kept per device).
  const [touchInput] = useState(hasTouchInput)
  const [touchpad, setTouchpad] = useState(readTouchpadPref)
  const keyboardInput = useRef<HTMLTextAreaElement | null>(null)
  const keyboardUnbind = useRef<(() => void) | null>(null)
  // noVNC moves focus to its canvas on every click or tap, which closes the phone keyboard. While that
  // keyboard is open, or the touchpad drives the pointer (the stage's rendered data-touchpad), the canvas
  // leaves focus where it is.
  const keyboardOpen = useRef(false)

  const syncCanvasFocus = useCallback(() => {
    if (rfb.current) {
      const touchpadOn = canvasHost.current?.hasAttribute('data-touchpad') ?? false
      rfb.current.focusOnClick = !keyboardOpen.current && !touchpadOn
    }
  }, [])

  const refresh = useCallback(async () => {
    // A reply that a newer request, a start result or a pushed event overtook is dropped by
    // the store; otherwise a slow `running: true` from before a stop repaints a dead screen.
    const request = beginScreenStatusRequest(bot)

    try {
      const next = await displayRequest<DisplayStatus>(bot, 'display.status')
      setScreenStatus(bot, next, request)
      setError(null)
    } catch (err) {
      if (isDisplayUnavailable(err)) {
        setScreenUnavailable(bot, request)
      }

      setError(err instanceof Error ? err.message : String(err))
    }
  }, [bot])

  useEffect(() => {
    void refresh()

    const offLease = host.onEvent('display.lease', (event: RpcEvent) => {
      const payload = event.payload as { lease?: DisplayLease } | undefined

      if (payload?.lease && isEventForBotScreen(bot, event, status?.profile_key)) {
        setScreenLease(bot, payload.lease)
      }
    })

    // A start/stop made outside this window (CLI, gateway auto-start, another Desktop) is
    // pushed by the serve-side runtime watcher. A stopped pane with no sibling portal or
    // hero mounted for this bot has no other way to learn of it.
    const offStatus = host.onEvent('display.status', (event: RpcEvent) => {
      const payload = event.payload as DisplayStatus | undefined

      if (payload?.profile_key && isEventForBotScreen(bot, event, status?.profile_key)) {
        setScreenStatus(bot, payload)
      }
    })

    return () => {
      offLease()
      offStatus()
    }
  }, [bot, refresh, status?.profile_key])

  const detach = useCallback((handBack = false) => {
    attachGeneration.current += 1

    // noVNC closes without a status. Intentional pane closure must send 1000
    // first; reconnect teardown must keep the human lease instead.
    if (handBack) {
      socket.current?.close(1000)
    }

    rfb.current?.disconnect()
    rfb.current = null
    socket.current?.close()
    socket.current = null
    retention.current?.()
    retention.current = null
    domCleanup.current?.()
    domCleanup.current = null
  }, [])

  const attach = useCallback(
    async (auto = false) => {
      if (!canvasHost.current) {
        return
      }

      if (!auto) {
        rapidEvictions.current = 0
      }

      detach()

      // The viewer hashes its lease id with crypto.subtle, and noVNC needs a secure context too.
      // A Webapp opened over plain HTTP from another machine has neither: never ask the bot for a
      // viewer there (the pane says why) instead of failing on a missing digest afterwards.
      if (!globalThis.crypto?.subtle) {
        setConn('error')

        return
      }

      const generation = attachGeneration.current
      setConn('attaching')
      setError(null)

      try {
        // Load the client BEFORE dialing: noVNC's Websock installs its own `onopen`, so a socket that
        // opened while the dynamic import was still in flight never hands it the open event.
        const Rfb = await loadRfb()
        const retain = await retainBotScreen(bot)

        if (generation !== attachGeneration.current) {
          retain()

          return
        }

        retention.current = retain
        // Re-present the id this window already minted: a reconnect (network blip, 4000 eviction, Reconnect
        // button) must keep the human's lease bound to THIS pane, or the new stream is watch-only and the
        // old lease can only be cleared by force. The server honours a minted id only on the connection
        // that minted it; a foreign or stale id is silently replaced.
        const priorViewer = screenStateFor($screenState.get(), bot)?.viewer?.id

        const observe = await displayRequest<DisplayObserveResult>(
          bot,
          'display.observe',
          priorViewer ? { viewer_id: priorViewer } : {}
        )

        const minted = { id: observe.viewer_id, hash: await viewerHash(observe.viewer_id) }
        setScreenStatus(bot, observe)
        const url = await resolveScreenWsUrl(bot, observe.ticket)

        if (generation !== attachGeneration.current || !canvasHost.current) {
          return
        }

        setScreenViewer(bot, minted)
        dialedAt.current = Date.now()
        const ws = new WebSocket(url)
        ws.binaryType = 'arraybuffer'
        socket.current = ws
        // noVNC 1.7's `disconnect` detail carries only {clean}; the bridge's verdict lives in
        // the raw close frame (4000 = control-taken). Listen here, before RFB installs its
        // own `onclose`, so the code is known by the time the disconnect event fires.
        let closeCode = 0
        ws.addEventListener('close', event => {
          closeCode = event.code
        })
        const priorBodyChildren =
          document.documentElement.dataset.hermesDesktopHost === 'browser' ? new Set(document.body.children) : null
        const client = new Rfb(canvasHost.current, ws, { shared: true })
        client.scaleViewport = true
        client.resizeSession = false
        client.focusOnClick = true
        client.background = 'transparent'
        client.qualityLevel = 7
        client.viewOnly = !leaseHeldBy(observe.lease, minted)
        client.addEventListener('connect', () => {
          if (generation === attachGeneration.current) {
            setConn('live')
            setEvicted(false)
          }
        })
        client.addEventListener('disconnect', event => {
          // noVNC logs "Tried changing state of a disconnected RFB object" if we later call
          // disconnect() on a client that already closed itself (eviction, stream loss).
          if (rfb.current === client) {
            rfb.current = null
            domCleanup.current?.()
            domCleanup.current = null
          }

          if (generation !== attachGeneration.current) {
            return
          }

          const reason = event.detail?.reason ?? ''

          if (closeCode === CLOSE_CONTROL_TAKEN || reason.includes('control-taken')) {
            // Evicted: the socket is dead, so the frozen frame must not stay up. Going idle
            // re-attaches in watch mode on a fresh ticket; a bridge that evicts every fresh
            // attach within the window is bounded, then lands in the error state + Reconnect.
            rapidEvictions.current =
              Date.now() - dialedAt.current < EVICTION_LOOP_WINDOW_MS ? rapidEvictions.current + 1 : 1

            if (rapidEvictions.current > MAX_RAPID_EVICTIONS) {
              setEvicted(false)
              setConn('error')
              setError(t.screen.controlTaken)
            } else {
              setEvicted(true)
              setConn('idle')
            }
          } else if (event.detail?.clean) {
            setConn('idle')
          } else {
            setConn('error')
            setError(reason || t.screen.streamLost)
          }

          void refresh()
        })
        rfb.current = client
        syncCanvasFocus()
        // Explicit user paste (forwarded as noVNC ClientCutText while holding), fallback cursor tag, and zoom settle.
        domCleanup.current = bindClientDomHooks(
          client,
          canvasHost.current,
          priorBodyChildren,
          () => rfb.current === client
        )
      } catch (err) {
        if (generation === attachGeneration.current) {
          setConn('error')
          setError(err instanceof Error ? err.message : String(err))
        }
      }
    },
    [bot, detach, refresh, syncCanvasFocus, t.screen.controlTaken, t.screen.streamLost]
  )

  // Visibility is not lifecycle: the stream stays attached while the pane is
  // hidden; only unmount tears it down (and hands control back server-side).
  useEffect(() => () => detach(true), [detach])

  useEffect(() => {
    if (status?.running && conn === 'idle') {
      void attach(true)
    }
  }, [attach, conn, status?.running])

  useEffect(() => {
    if (rfb.current) {
      rfb.current.viewOnly = !iHold

      if (iHold) {
        rfb.current.focus()
      }
    }

    if (!iHold) {
      keyboardInput.current?.blur()
    }
  }, [iHold])

  // The callback ref binds the phone keyboard to whichever client is current when a key arrives.
  const keyboardRef = useCallback(
    (el: HTMLTextAreaElement | null) => {
      keyboardUnbind.current?.()
      keyboardUnbind.current = null
      keyboardInput.current = el

      if (!el) {
        return
      }

      const offKeys = bindPhoneKeyboard(el, (keysym, code, down) => {
        const client = rfb.current

        if (client && !client.viewOnly) {
          client.sendKey(keysym, code, down)
        }
      })

      const onFocus = () => {
        keyboardOpen.current = true
        syncCanvasFocus()
      }

      const onBlur = () => {
        keyboardOpen.current = false
        syncCanvasFocus()
      }

      el.addEventListener('focus', onFocus)
      el.addEventListener('blur', onBlur)
      keyboardUnbind.current = () => {
        offKeys()
        el.removeEventListener('focus', onFocus)
        el.removeEventListener('blur', onBlur)
        keyboardOpen.current = false
        syncCanvasFocus()
      }
    },
    [syncCanvasFocus]
  )

  const openKeyboard = useCallback(() => {
    const el = keyboardInput.current

    // Blur first: a textarea whose keyboard was dismissed keeps focus, and focusing it again would not
    // bring the keyboard back. Both run inside the tap, which is what lets the browser open it.
    el?.blur()
    el?.focus({ preventScroll: true })
  }, [])

  const toggleTouchpad = useCallback(() => {
    setTouchpad(on => {
      writeTouchpadPref(!on)

      return !on
    })
  }, [])

  const touchpadActive = touchInput && touchpad && iHold && conn === 'live'

  useEffect(() => {
    const container = canvasHost.current

    if (!touchpadActive || !container) {
      return
    }

    // The stage already carries data-touchpad here, and no longer does when the cleanup runs.
    syncCanvasFocus()
    const client = rfb.current

    if (client) {
      // A dot where the remote cursor is invisible, so the touchpad's pointer is always findable.
      client.showDotCursor = true
    }

    const off = bindTouchpad(container, () => container.querySelector('canvas'))

    return () => {
      off()
      syncCanvasFocus()

      if (client) {
        client.showDotCursor = false
      }
    }
  }, [syncCanvasFocus, touchpadActive])

  const start = useCallback(async () => {
    setBusy(true)

    try {
      const next = await displayRequest<DisplayStatus>(bot, 'display.start')
      setScreenStatus(bot, next)
      setConn('idle')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }, [bot])

  // The pending default-image switch: both answers pin an image server-side, so the card
  // disappears after either; approve leaves the container to be recreated on next terminal use.
  const decideImageSwitch = useCallback(
    async (approve: boolean) => {
      setBusy(true)

      try {
        const next = await displayRequest<DisplayStatus>(bot, 'display.switchSandboxImage', { approve })
        setScreenStatus(bot, next)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setBusy(false)
      }
    },
    [bot]
  )

  const takeOver = useCallback(async () => {
    // The button is disabled without a viewer; the guard keeps a keyboard-activated
    // stale closure from sending an empty viewer_id the server rejects.
    if (!viewer) {
      return
    }

    setBusy(true)

    try {
      const result = await displayRequest<{ lease: DisplayLease }>(bot, 'display.lease.acquire', {
        viewer_id: viewer.id
      })

      setScreenLease(bot, result.lease)

      if (conn !== 'live') {
        void attach()
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }, [attach, bot, conn, viewer])

  // `force` is the escape hatch for a lease this window no longer owns (a reload
  // minted a fresh viewer id; the old one still holds): the server refuses a
  // plain release from anyone but the holder.
  const handBack = useCallback(
    async (force = false) => {
      setBusy(true)

      try {
        const params = force ? { force: true } : { viewer_id: viewer?.id }
        const result = await displayRequest<{ lease: DisplayLease }>(bot, 'display.lease.release', params)
        setScreenLease(bot, result.lease)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setBusy(false)
      }
    },
    [bot, viewer?.id]
  )

  if (state?.unavailable) {
    // A managed (Hermes Cloud) backend cannot be self-updated: its release is the platform's
    // choice, so say Screen has not reached it yet instead of an update instruction (#120852).
    const description = isManagedBackend(bot) ? t.screen.portalUnavailableManaged : t.screen.portalUnavailable

    return <EmptyState description={description} title={t.screen.unavailableTitle} />
  }

  if (status && !status.supported) {
    return <EmptyState description={t.screen.unsupportedBody} title={t.screen.unsupportedTitle} />
  }

  if (status && !status.installed) {
    return <ScreenNotInstalled bot={bot} onInstalled={next => setScreenStatus(bot, next)} status={status} />
  }

  if (status && !status.running && status.image_switch) {
    const sw = status.image_switch

    return (
      <div className="grid min-h-48 place-items-center p-6 text-center" data-slot="bot-screen-state">
        <div className="flex max-w-md flex-col items-center gap-2" data-slot="bot-screen-state-card">
          <div className="text-sm font-medium" data-slot="bot-screen-state-title">
            {t.screen.imageSwitchTitle}
          </div>
          <div className="text-xs text-muted-foreground" data-slot="bot-screen-state-body">
            {t.screen.imageSwitchBody(sw.current_image, sw.target_image)}
          </div>
          <div className="flex gap-2">
            <Button disabled={busy} onClick={() => void decideImageSwitch(true)} size="sm">
              {busy ? <GlyphSpinner /> : <Codicon name="arrow-swap" />}
              {t.screen.imageSwitchApprove}
            </Button>
            <Button disabled={busy} onClick={() => void decideImageSwitch(false)} size="sm" variant="ghost">
              {t.screen.imageSwitchKeep}
            </Button>
          </div>
          {error ? (
            <div className="text-xs text-ds-danger" data-slot="bot-screen-state-error">
              {error}
            </div>
          ) : null}
        </div>
      </div>
    )
  }

  if (status && !status.running) {
    return (
      <div className="grid min-h-48 place-items-center p-6 text-center" data-slot="bot-screen-state">
        <div className="flex flex-col items-center gap-2" data-slot="bot-screen-state-card">
          <div className="text-sm font-medium" data-slot="bot-screen-state-title">
            {t.screen.stoppedTitle}
          </div>
          <div className="text-xs text-muted-foreground" data-slot="bot-screen-state-body">
            {status.blocker ?? t.screen.stoppedBody}
          </div>
          <Button disabled={busy || Boolean(status.blocker)} onClick={() => void start()} size="sm">
            {busy ? <GlyphSpinner /> : <Codicon name="play" />}
            {t.screen.start}
          </Button>
          {error ? (
            <div className="text-xs text-ds-danger" data-slot="bot-screen-state-error">
              {error}
            </div>
          ) : null}
        </div>
      </div>
    )
  }

  const humanOther = lease?.holder === 'human' && !iHold

  return (
    <div className="flex h-full min-h-0 flex-col" data-slot="bot-screen-pane">
      <div className="flex flex-wrap items-center gap-2 border-b px-3 py-1.5 text-xs" data-slot="bot-screen-header">
        <Codicon name="device-desktop" />
        <span className="font-medium" data-slot="bot-screen-title">
          {t.screen.title}
        </span>
        {status?.display ? (
          <span className="text-muted-foreground" data-slot="bot-screen-meta">
            {status.display} · {status.geometry}
          </span>
        ) : null}
        {status?.placement?.startsWith('terminal:') ? (
          // Where the desktop lives matters for what a takeover can reach: inside the terminal's sandbox,
          // not on the gateway host.
          <span
            className="rounded bg-(--ui-bg-tertiary) px-1.5 py-0.5 text-muted-foreground"
            data-slot="bot-screen-badge"
            data-tone="sandbox"
          >
            {t.screen.placementSandbox(status.placement.slice('terminal:'.length))}
          </span>
        ) : null}
        <span className="grow" />
        {lease?.holder === 'human' && lease.reason ? (
          // Why control was taken stays readable while the human acts.
          <span
            className="max-w-[40%] truncate rounded bg-ds-warning/15 px-2 py-0.5 text-ds-warning"
            data-slot="bot-screen-badge"
            data-tone="reason"
            title={lease.reason}
          >
            <Codicon name="bell" /> {lease.reason}
          </span>
        ) : null}
        <ScreenHolderBadge humanOther={humanOther} iHold={iHold} labels={t.screen} />
        {iHold && touchInput ? (
          <>
            <Tip label={t.screen.keyboardHint}>
              <Button
                aria-label={t.screen.keyboard}
                data-slot="bot-screen-keyboard"
                onClick={openKeyboard}
                size="sm"
                variant="ghost"
              >
                <Codicon name="keyboard" />
              </Button>
            </Tip>
            <Tip label={t.screen.touchpadHint}>
              <Button
                aria-label={t.screen.touchpad}
                aria-pressed={touchpad}
                data-slot="bot-screen-touchpad"
                onClick={toggleTouchpad}
                size="sm"
                variant={touchpad ? 'secondary' : 'ghost'}
              >
                <Codicon name="inspect" />
              </Button>
            </Tip>
          </>
        ) : null}
        {iHold ? (
          <Button disabled={busy} onClick={() => void handBack()} size="sm" variant="secondary">
            <Codicon name="debug-continue" /> {t.screen.handBack}
          </Button>
        ) : (
          <>
            {humanOther ? (
              <Tip label={t.screen.handBackForceHint}>
                <Button disabled={busy} onClick={() => void handBack(true)} size="sm" variant="secondary">
                  <Codicon name="debug-continue" /> {t.screen.handBackForce}
                </Button>
              </Tip>
            ) : null}
            {/* The lease is granted to a server-minted viewer id; until `display.observe` has
                minted one for this attach a Take over could only send an empty id and dead-end
                on "viewer_id required". Reconnect is the way to mint one. */}
            <Button disabled={busy || conn === 'attaching' || !viewer} onClick={() => void takeOver()} size="sm">
              <Codicon name="record-keys" /> {t.screen.takeOver}
            </Button>
          </>
        )}
        <Tip label={t.screen.reconnect}>
          <Button
            aria-label={t.screen.reconnect}
            disabled={conn === 'attaching'}
            onClick={() => void attach()}
            size="sm"
            variant="ghost"
          >
            <Codicon name="refresh" />
          </Button>
        </Tip>
      </div>
      {/* The inset ring sits on the always-black remote screen, not on a themed surface, so it keeps a
          fixed bright red rather than the light/dark ds- status roles. */}
      <div
        className={
          iHold ? 'relative min-h-0 grow bg-black ring-2 ring-inset ring-red-500/70' : 'relative min-h-0 grow bg-black'
        }
        data-holding={iHold || undefined}
        data-slot="bot-screen-stage"
      >
        {/* data-terminal: the same keyboard-ownership marker the terminal pane uses, so the app's
            type-to-focus / bare-key shortcuts never steal keystrokes meant for the remote screen.
            data-remote-screen: tells the ⌘W close-tab router this is NOT a local terminal tab —
            the chord belongs to the remote desktop, nothing local should close. */}
        <div
          className="absolute inset-0"
          data-remote-screen=""
          data-terminal=""
          data-touchpad={touchpadActive || undefined}
          ref={canvasHost}
          style={touchpadActive ? { touchAction: 'none' } : undefined}
        />
        {iHold && touchInput ? (
          // Focused by the Keyboard button to raise the phone keyboard; screen-keyboard.ts replays what is
          // typed into it. 16px text keeps iOS from zooming in on focus.
          <textarea
            aria-label={t.screen.keyboard}
            autoCapitalize="off"
            autoComplete="off"
            autoCorrect="off"
            className="pointer-events-none absolute top-0 left-0 size-px resize-none overflow-hidden border-0 bg-transparent p-0 text-base opacity-0"
            data-slot="bot-screen-keyboard-input"
            data-terminal=""
            ref={keyboardRef}
            spellCheck={false}
            tabIndex={-1}
          />
        ) : null}
        {conn === 'attaching' ? (
          <div
            className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-white/70"
            data-slot="bot-screen-attaching"
          >
            <GlyphSpinner /> {t.screen.attaching}
          </div>
        ) : null}
        {/* These banners sit on the always-black remote screen, not on a themed surface, so they keep
            fixed dark tints rather than the light/dark ds- status roles. */}
        {evicted ? (
          <div
            className="pointer-events-none absolute inset-x-0 top-0 bg-amber-950/80 px-3 py-1.5 text-center text-xs text-amber-100"
            data-slot="bot-screen-banner"
            data-tone="warn"
          >
            {t.screen.controlTaken}
          </div>
        ) : null}
        {conn === 'error' && error ? (
          <div
            className="absolute inset-x-0 bottom-0 bg-red-950/80 px-3 py-1.5 text-xs text-red-200"
            data-slot="bot-screen-banner"
            data-tone="error"
          >
            {error}
          </div>
        ) : null}
        <ScreenNeedsHttps label={t.screen.needsHttps} />
      </div>
    </div>
  )
}
