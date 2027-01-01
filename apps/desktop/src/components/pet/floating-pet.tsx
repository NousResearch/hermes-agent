import { useStore } from '@nanostores/react'
import { type CSSProperties, useCallback, useEffect, useRef, useState } from 'react'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { useRouteOverlayActive } from '@/app/hooks/use-route-overlay-active'
import { sendPetQuestion } from '@/app/session/hooks/use-prompt-actions/pet-question'
import { useWindowTopDragInset } from '@/app/shell/use-touch-titlebar'
import { PetHeartField } from '@/components/chat/vibe-hearts'
import { PetBubble } from '@/components/pet/pet-bubble'
import { browserUiScale, layoutRect, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { persistString, storedString } from '@/lib/storage'
import { $changeEventsAvailable, $petChange } from '@/store/live-sync'
import {
  $petAtRest,
  $petChatLayout,
  $petInfo,
  $petProfile,
  $petRoamDir,
  $petRoamMode,
  clearPetUnread,
  hasPetSpriteForMeta,
  mergePetInfoMeta,
  type PetInfo,
  type PetInfoMeta,
  petProfile,
  setPetInfo
} from '@/store/pet'
import { $petChatBySession } from '@/store/pet-chat'
import { resetPetGallery, setPetScale } from '@/store/pet-gallery'
import {
  $petChatOpen,
  $petOverlayActive,
  $petOverlayVisible,
  closePetChatWithRest,
  initPetOverlayBridge,
  popInPet,
  popOutPet,
  restorePetOverlay,
  setPetChatOpen
} from '@/store/pet-overlay'
import { $petPluginMessage, sayPetMessage } from '@/store/pet-plugin-messages'
import { $onBattery } from '@/store/power'
import { currentSessionId } from '@/store/preview-ownership'
import { $gatewayState } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { isSecondaryWindow } from '@/store/windows'
import { useTheme } from '@/themes/context'

import { clampPetPoint, loadPetPosition, PET_POSITION_KEY, type PetPoint, petViewport } from './pet-bounds'
import {
  COMPACT_PANEL_H,
  COMPACT_PANEL_W,
  EXPANDED_PANEL_H,
  EXPANDED_PANEL_W,
  PANEL_GAP,
  PetChatPanel
} from './pet-chat-panel'
import { PetClickEffects } from './pet-click-effects'
import { PET_FOCUS_MIN_GAP_MS, PET_STARTUP_RETRY_MS, petInfoPollIntervalMs } from './pet-info-poll'
import { computeOverlayLayout, type ScreenArea } from './pet-pixel-chrome'
import { PetSprite, roamWalkRow } from './pet-sprite'
import { usePetCompanion } from './use-pet-companion'
import { usePetRoam } from './use-pet-roam'
import { type PetZoomAnchor, usePetZoomGesture } from './use-pet-zoom-gesture'

// The sprite art faces left by default, so mirror it when the pet's center sits
// on the left half of the window — it always faces inward, toward the content.
function facing(leftX: number, petW: number): string {
  return leftX + petW / 2 < petViewport().width / 2 ? 'scaleX(-1)' : 'none'
}

// Below this much pointer travel, a press counts as a click, not a drag.
const PET_CLICK_SLOP_PX = 4

// Sprites already fetched for other profiles, so switching between chats of
// different profiles swaps the mascot at once; the pull below still validates
// the cached copy against `pet.info.meta` before trusting it.
const petInfoByProfile = new Map<string, PetInfo>()

/**
 * In-window floating petdex mascot. Always-on-top within the app, draggable,
 * and reactive to agent activity via `$petState`. Fetches the active pet via
 * the shared `pet.info` RPC; renders nothing until a pet is installed +
 * enabled.
 *
 * Adopting a pet is fully in-app: type `/pet boba` in the composer. That
 * writes `display.pet.*` from the slash worker, so we keep polling `pet.info`
 * while no pet is active and the mascot pops in within a few seconds — no
 * reload, no CLI. Once a pet is live we still refresh more slowly so generated
 * pets rewritten on disk (or renamed/rebuilt by the hatch flow) repaint without
 * restarting the app.
 *
 * Event-capable backends also drive refreshes via `pet.changed`, but a slow
 * backstop poll stays in place: the watcher seeds the pet signature silently
 * at gateway boot and only broadcasts when it *moves*, and the one-shot
 * connect pull can race a still-warming `pet.info` (fail-open enabled:false).
 * Without the backstop the mascot stays hidden until Settings re-seeds it.
 *
 * Promotion to a separate frameless OS-level window is a follow-up — the
 * sprite + state logic here is reused as-is, only the host changes.
 */
export function FloatingPet() {
  const { requestGateway } = useGatewayRequest()
  const petKey = useStore($petProfile)
  const { resolvedMode } = useTheme()
  const gatewayState = useStore($gatewayState)
  const info = useStore($petInfo)
  const changeEventsAvailable = useStore($changeEventsAvailable)
  const petChange = useStore($petChange)
  const overlayActive = useStore($petOverlayActive)
  const overlayVisible = useStore($petOverlayVisible)
  const roamMode = useStore($petRoamMode)
  const roamEnabled = roamMode === 'window'
  const atRest = useStore($petAtRest)
  const roamDir = useStore($petRoamDir)
  const routeOverlayOpen = useRouteOverlayActive()
  const chatOpen = useStore($petChatOpen)
  const focusedStoredSessionId = useStore($focusedStoredSessionId)
  const chatFocus = currentSessionId(focusedStoredSessionId) ?? ''
  const chatMessages = useStore($petChatBySession)[chatFocus] ?? []
  const petStyle = useStore($petChatLayout)
  const busy = useStore(PRIMARY_SESSION_VIEW.$busy)
  const pluginMessage = useStore($petPluginMessage)
  const petName = info.displayName?.trim() || 'Companion'
  // Native drag chrome (classic titlebar band / redesign rail-top strip). Electron hit-tests
  // app-region through stacking, so the pet must never sit behind it — clamp, don't just z-index.
  const topInset = useWindowTopDragInset()

  const [position, setPosition] = useState<PetPoint>(() => loadPetPosition(topInset))
  const [draggingUi, setDraggingUi] = useState(false)
  const containerRef = useRef<HTMLDivElement | null>(null)
  // The facing mirror lives on the sprite wrapper, not the container, so the
  // speech bubble (a container child) never renders flipped/backwards.
  const spriteWrapRef = useRef<HTMLDivElement | null>(null)
  const petW = (info.frameW ?? 192) * (info.scale ?? 0.33)
  const petH = (info.frameH ?? 208) * (info.scale ?? 0.33)
  // Soft contact shadow, sized off the pet so every scale/species grounds the
  // same way (cf. lairp's per-actor feet ellipse). Lighter on light backgrounds.
  const shadowW = Math.round(petW * 0.55)
  const shadowH = Math.max(3, Math.round(shadowW * 0.28))
  const shadowAlpha = resolvedMode === 'light' ? 0.2 : 0.55
  // Live drag offset (pointer → element top-left). Drag updates the DOM
  // directly to avoid a React re-render (and canvas reflow) per pointermove —
  // state is only committed on release (or per frame while chat/bubble is open
  // so the adaptive chatbox + tail follow smoothly).
  const dragRef = useRef<{ downX: number; downY: number; dx: number; dy: number; moved: boolean; x: number; y: number } | null>(null)

  const handleAsk = useCallback(
    (text: string) => {
      const sessionId = currentSessionId($focusedStoredSessionId.get()) ?? ''

      void sendPetQuestion(requestGateway, sessionId, text).then(result => {
        if (!result.ok) {
          sayPetMessage('pet', $petInfo.get().displayName?.trim() || 'Pet', `couldn't ask: ${result.error}`, {
            tone: 'error'
          })
        }
      })
    },
    [requestGateway]
  )

  const handleOpenChat = useCallback(() => {
    setPetChatOpen(true)
  }, [])

  const handleMinimizeChat = useCallback(() => {
    setPetChatOpen(false)
  }, [])

  const handleCloseChat = useCallback(() => {
    closePetChatWithRest()
  }, [])

  const companion = usePetCompanion({
    busy,
    chatFocus,
    chatMessages,
    chatOpen,
    onAsk: handleAsk,
    onOpenChat: handleOpenChat,
    pluginMessage
  })

  const { cancelPendingClick, recordPetClick } = companion

  const hasVisibleBubble = Boolean(
    !chatOpen &&
      !draggingUi &&
      (companion.chatCue || companion.petPending || companion.hasUnreadAnswer || pluginMessage)
  )
  const needsLayoutTrackingRef = useRef(false)
  needsLayoutTrackingRef.current = chatOpen || hasVisibleBubble
  const allowWanderRef = useRef(true)
  allowWanderRef.current = !chatOpen && !hasVisibleBubble && !companion.clickExpression

  // Keep the *whole* pet on-screen at its current size and below the native
  // drag chrome, so growing it near an edge can't leave the window cropping it.
  // Shared by drag + the reclamp effect.
  const clamp = useCallback(
    ({ x, y }: PetPoint): PetPoint => clampPetPoint(x, y, petW, petH, topInset),
    [petW, petH, topInset]
  )

  // Fetch pet.info on connect. pet.changed re-runs this effect when the
  // signature moves; a slow backstop covers silent seed + cold-start races.
  // Older backends (no change_events) keep the legacy fast-while-inactive poll.
  const active = info.enabled && Boolean(info.spritesheetBase64)
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    let cancelled = false
    let lastPullAt = -Infinity

    // pet.changed is a refresh hint, never a verdict: its payload names no
    // profile (it describes the backend's own agent), while the pet follows the
    // open chat's agent, and a saved event outlives window-agent switches. The
    // pull below asks the shown agent; an unchanged revision still
    // short-circuits there via hasPetSpriteForMeta + mergePetInfoMeta.
    const pull = async () => {
      lastPullAt = Date.now()
      try {
        if (active) {
          try {
            const meta = await requestGateway<PetInfoMeta>('pet.info.meta', { profile: petProfile() })

            if (cancelled || !meta) {
              return
            }

            if (!meta.enabled) {
              setPetInfo({ enabled: false })

              return
            }

            const current = $petInfo.get()

            if (hasPetSpriteForMeta(current, meta)) {
              const merged = mergePetInfoMeta(current, meta)

              if (merged !== current) {
                setPetInfo(merged)
              }

              return
            }
          } catch {
            // Older gateways may not have pet.info.meta yet; fall back to pet.info.
          }
        }

        // Send-once semantics (#54730): tell the gateway which spritesheet
        // revision we already hold so an unchanged multi-MB sheet is not
        // re-sent over the WebSocket on every backstop refresh.
        const held = $petInfo.get()
        const knownRevision = held.enabled && held.spritesheetBase64 ? held.spritesheetRevision : undefined

        const next = await requestGateway<PetInfo & { spritesheetUnchanged?: boolean }>('pet.info', {
          knownRevision,
          profile: petProfile()
        })

        if (!cancelled && next) {
          const current = $petInfo.get()

          if (next.enabled && next.spritesheetUnchanged && !next.spritesheetBase64) {
            // Gateway confirmed our held sheet is current; keep the bytes.
            next.spritesheetBase64 = current.spritesheetBase64
          }

          if (
            next.enabled &&
            current.enabled &&
            current.slug === next.slug &&
            current.displayName === next.displayName &&
            current.scale === next.scale &&
            current.spritesheetRevision &&
            current.spritesheetRevision === next.spritesheetRevision
          ) {
            return
          }

          setPetInfo(next)
        }
      } catch {
        // cosmetic feature — never surface gateway errors
      }
    }

    const isViewed = () => document.visibilityState === 'visible' && document.hasFocus()

    const pullIfViewed = () => {
      if (isViewed()) {
        void pull()
      }
    }

    let timer: null | number = null

    const stopTimer = () => {
      if (timer !== null) {
        window.clearInterval(timer)
        timer = null
      }
    }

    const startTimer = () => {
      if (timer === null) {
        const intervalMs = petInfoPollIntervalMs(changeEventsAvailable, active, $onBattery.get())
        timer = window.setInterval(pullIfViewed, intervalMs)
      }
    }

    const restartTimerIfViewed = () => {
      stopTimer()

      if (isViewed()) {
        startTimer()
      }
    }

    const syncViewed = () => {
      if (isViewed()) {
        startTimer()

        if (Date.now() - lastPullAt >= PET_FOCUS_MIN_GAP_MS) {
          void pull()
        }
      } else {
        stopTimer()
      }
    }

    void pull()

    if (isViewed()) {
      startTimer()
    }

    const onPowerResume = () => {
      if (!cancelled) {
        void pull()
      }
    }

    const stopBattery = $onBattery.listen(restartTimerIfViewed)
    const stopPower = window.hermesDesktop?.onPowerResume?.(onPowerResume)
    window.addEventListener('focus', syncViewed)
    window.addEventListener('blur', syncViewed)
    document.addEventListener('visibilitychange', syncViewed)

    // Cover the cold-start race where the first pull hit fail-open enabled:false
    // before the pet store was warm. Skip further retries once the mascot is live.
    const startupRetryTimers = PET_STARTUP_RETRY_MS.map(delay =>
      window.setTimeout(() => {
        if (cancelled) {
          return
        }

        const current = $petInfo.get()

        if (current.enabled && current.spritesheetBase64) {
          return
        }

        pullIfViewed()
      }, delay)
    )

    return () => {
      cancelled = true
      stopBattery()
      stopPower?.()
      window.removeEventListener('focus', syncViewed)
      window.removeEventListener('blur', syncViewed)
      document.removeEventListener('visibilitychange', syncViewed)

      for (const id of startupRetryTimers) {
        window.clearTimeout(id)
      }

      stopTimer()
    }
  }, [gatewayState, active, changeEventsAvailable, petChange, petKey, requestGateway])

  // Pets are per-profile and follow the focused chat's profile. On a change,
  // park the previous profile's mascot, show the new one's cached sprite (or
  // nothing) and let the pull above, which re-runs on `petKey`, validate it.
  useEffect(
    () =>
      $petProfile.listen((next, previous) => {
        const held = $petInfo.get()

        if (held.enabled && held.spritesheetBase64) {
          petInfoByProfile.set(previous, held)
        }

        setPetInfo(petInfoByProfile.get(next) ?? { enabled: false })
        resetPetGallery()
      }),
    []
  )

  // Wire the overlay control channel once, only in the primary window — the
  // pop-out overlay belongs to it (main.ts positions it against the main
  // window and routes control messages back to it).
  useEffect(() => {
    if (isSecondaryWindow()) {
      return
    }

    return initPetOverlayBridge()
  }, [])

  // Returning to the app (by any route, not just the mail icon) clears the pet's
  // "new message" hint — you've seen it now.
  useEffect(() => {
    if (isSecondaryWindow()) {
      return
    }

    const onFocus = () => clearPetUnread()
    window.addEventListener('focus', onFocus)

    return () => window.removeEventListener('focus', onFocus)
  }, [])

  // Restore a popped-out pet on boot, once the pet has loaded (so we never spawn
  // an empty overlay window). Primary window only; runs at most once.
  const restoredRef = useRef(false)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (isSecondaryWindow() || restoredRef.current || !active) {
      return
    }

    restoredRef.current = true
    restorePetOverlay()
  }, [active])

  // Never strand or crop the pet: re-clamp (and persist) whenever the viewport
  // shrinks or the pet's own size changes (wheel/slider). `clamp` carries the
  // current size, so depending on it covers both triggers.
  useEffect(() => {
    const reclamp = () =>
      setPosition(prev => {
        const next = clamp(prev)

        if (next.x === prev.x && next.y === prev.y) {
          return prev
        }

        persistString(PET_POSITION_KEY, JSON.stringify(next))

        return next
      })

    reclamp()
    window.addEventListener('resize', reclamp)
    // The Webapp's CSS zoom need not fire `resize` from every host path, and
    // Blink can lag the layout box for two frames after it changes; the zoom
    // bridge reports the change and the settle pass re-measures at the new scale.
    const stopZoom = onBrowserZoomSettled(reclamp)

    return () => {
      window.removeEventListener('resize', reclamp)
      stopZoom()
    }
  }, [clamp])

  // Heal a position persisted before the chrome inset existed (the pet parked on the
  // titlebar): `loadPetPosition` already renders it below the band, so write that
  // rescued spot back instead of leaving the stale values in storage.
  useEffect(() => {
    const stored = storedString(PET_POSITION_KEY)
    const current = JSON.stringify(position)

    if (stored !== current) {
      persistString(PET_POSITION_KEY, current)
    }
    // Mount-only: moves persist at the point they happen (drag, roam, zoom).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const onPointerDown = useCallback((e: React.PointerEvent) => {
    if (e.button !== 0) {
      return
    }

    const el = containerRef.current

    if (!el) {
      return
    }

    // `position: fixed` left/top are layout CSS pixels. Under the Webapp's CSS
    // zoom both the measured box and the pointer are in screen pixels, so convert
    // once here and keep the whole drag in layout space (#165956).
    const rect = layoutRect(el)
    const scale = browserUiScale(el)
    const pointerX = e.clientX / scale
    const pointerY = e.clientY / scale

    // Strictly locked inside Hermes: no Shift-click or gesture pop-out. Only
    // switching Settings → Where to roam → Desktop moves the pet out.
    dragRef.current = {
      downX: e.clientX,
      downY: e.clientY,
      dx: pointerX - rect.left,
      dy: pointerY - rect.top,
      moved: false,
      x: rect.left,
      y: rect.top
    }
    el.setPointerCapture(e.pointerId)
    el.style.cursor = 'grabbing'
  }, [])

  const onPointerMove = useCallback(
    (e: React.PointerEvent) => {
      const drag = dragRef.current
      const el = containerRef.current

      if (!drag || !el) {
        return
      }

      if (!drag.moved && Math.hypot(e.clientX - drag.downX, e.clientY - drag.downY) > PET_CLICK_SLOP_PX) {
        drag.moved = true
        setDraggingUi(true)
        cancelPendingClick()
      }

      const scale = browserUiScale(el)
      const next = clamp({ x: e.clientX / scale - drag.dx, y: e.clientY / scale - drag.dy })
      drag.x = next.x
      drag.y = next.y
      // Mutate the DOM directly — no setState, so no re-render while dragging
      // idle. When a chatbox or bubble is open, also sync state so the adaptive
      // panel and speech tail follow the pet smoothly inside the Hermes window.
      el.style.left = `${next.x}px`
      el.style.top = `${next.y}px`

      if (spriteWrapRef.current) {
        spriteWrapRef.current.style.transform = facing(next.x, petW)
      }

      if (needsLayoutTrackingRef.current) {
        setPosition(next)
      }
    },
    [cancelPendingClick, clamp, petW]
  )

  const onPointerUp = useCallback(
    (e: React.PointerEvent) => {
      const drag = dragRef.current

      if (drag) {
        dragRef.current = null
        setDraggingUi(false)
        const committed = { x: drag.x, y: drag.y }
        setPosition(committed)
        persistString(PET_POSITION_KEY, JSON.stringify(committed))

        // Clean click (single / double / rapid) triggers the shared companion
        // expressions and chat-icon cue directly inside Hermes — never auto-opens
        // chat and never pops the pet out of the window.
        if (!drag.moved && Math.hypot(e.clientX - drag.downX, e.clientY - drag.downY) <= PET_CLICK_SLOP_PX) {
          recordPetClick()
        }
      }

      const el = containerRef.current

      if (el) {
        el.style.cursor = 'grab'
        el.releasePointerCapture?.(e.pointerId)
      }
    },
    [recordPetClick]
  )

  // Alt+wheel over the pet resizes it (persisted via the same path as the
  // settings slider). Zoom toward the cursor — shift the top-left so the pixel
  // under the pointer stays put — so the pet grows in place instead of running
  // off. The reclamp effect (via `clamp`) still guarantees it stays on-screen.
  const onScale = useCallback(
    (next: number, { clientX, clientY, ratio }: PetZoomAnchor) => {
      setPetScale(requestGateway, next)
      // The anchor arrives in screen pixels; the stored position is layout px.
      const scale = browserUiScale(containerRef.current)
      const anchorX = clientX / scale
      const anchorY = clientY / scale
      setPosition(prev => {
        const at = clampPetPoint(
          anchorX - (anchorX - prev.x) * ratio,
          anchorY - (anchorY - prev.y) * ratio,
          (info.frameW ?? 192) * next,
          (info.frameH ?? 208) * next,
          topInset
        )

        persistString(PET_POSITION_KEY, JSON.stringify(at))

        return at
      })
    },
    [requestGateway, info.frameW, info.frameH, topInset]
  )

  usePetZoomGesture(containerRef, onScale, active && !overlayActive)

  // Commit a roamed-to position back to React state + storage when the wander
  // loop settles, so the inline style matches the DOM once the loop stops
  // driving it imperatively. Stable identity keeps the roam effect from
  // restarting every render.
  const commitRoamPosition = useCallback((point: PetPoint) => {
    setPosition(point)
    persistString(PET_POSITION_KEY, JSON.stringify(point))
  }, [])

  const isDragging = useCallback(() => dragRef.current !== null, [])
  const allowRoamWander = useCallback(() => allowWanderRef.current, [])
  const onRoamFrame = useCallback((point: PetPoint) => {
    if (needsLayoutTrackingRef.current) {
      setPosition(point)
    }
  }, [])

  // Roam only the in-window pet, only while it's idle (agent at rest) and not
  // popped out into the OS overlay. Activity pauses the wander; the pet reacts
  // in place, then resumes strolling when the turn ends.
  //
  // Gated on the *window* roaming mode: Desktop mode is carried out by the
  // popped-out overlay (`useDesktopPetRoam`), never by this in-window loop, so
  // the two modes can't both drive one pet. When the chatbox/bubble is open,
  // `allowWander` pauses strolls while letting gravity drops finish smoothly
  // with the chatbox following via `onFrame`.
  usePetRoam({
    allowWander: allowRoamWander,
    commit: commitRoamPosition,
    containerRef,
    enabled: roamEnabled && active && !overlayActive && atRest,
    isInteracting: isDragging,
    loopMs: info.loopMs ?? 1100,
    onFrame: onRoamFrame,
    overlayOpen: routeOverlayOpen,
    petH,
    petW,
    topInset
  })

  // Roaming mode is the ONLY authority for popping the pet out of or back into
  // the Hermes window: Desktop mode pops it out to the OS overlay; Hermes window
  // and Off modes strictly lock it inside Hermes (`popInPet` if an overlay is open).
  useEffect(() => {
    if (!active || isSecondaryWindow()) {
      return
    }

    if (roamMode !== 'desktop') {
      if (overlayActive) {
        popInPet()
      }

      return
    }

    if (overlayActive) {
      return
    }

    const petEl = containerRef.current

    if (petEl) {
      const rect = layoutRect(petEl)
      popOutPet({ height: rect.height, width: rect.width, x: rect.left, y: rect.top })
    }
  }, [active, overlayActive, roamMode])

  // While roaming, drive the directional run row + mirror from the travel
  // direction; at rest, fall back to the inward-facing static mascot.
  const walk = roamWalkRow(roamDir, info.stateRows)

  // While popped out AND the desktop overlay is actually visible, hide the
  // in-window mascot so there aren't two. Keeping it rendered while a cold
  // overlay loads eliminates the blank vanish gap on first Desktop switch.
  if (!info.enabled || !info.spritesheetBase64 || (overlayActive && overlayVisible)) {
    return null
  }

  const vp = petViewport()
  const screenArea: ScreenArea = {
    availHeight: Math.max(1, vp.height - topInset),
    availLeft: 0,
    availTop: topInset,
    availWidth: Math.max(1, vp.width)
  }
  const boxW = chatOpen ? (companion.chatExpanded ? EXPANDED_PANEL_W : COMPACT_PANEL_W) : companion.bubbleSize.w
  const boxH = chatOpen ? (companion.chatExpanded ? EXPANDED_PANEL_H : COMPACT_PANEL_H) : companion.bubbleSize.h
  const layout =
    chatOpen || hasVisibleBubble
      ? computeOverlayLayout({
          boxH,
          boxW,
          gap: PANEL_GAP,
          petEdgePad: 8,
          petH,
          petScreenX: position.x,
          petScreenY: position.y,
          petW,
          screen: screenArea
        })
      : null

  const side = layout?.side ?? 'above'
  const bubbleCenterX = Math.max(
    companion.bubbleSize.w / 2 + 8,
    Math.min(position.x + petW / 2, Math.max(companion.bubbleSize.w / 2 + 8, vp.width - companion.bubbleSize.w / 2 - 8))
  )
  const bubbleCenterY = Math.max(
    topInset + companion.bubbleSize.h / 2 + 8,
    Math.min(
      position.y + petH / 2,
      Math.max(topInset + companion.bubbleSize.h / 2 + 8, vp.height - companion.bubbleSize.h / 2 - 8)
    )
  )
  const bubbleSlotStyle: CSSProperties =
    side === 'above'
      ? {
          bottom: Math.max(8, vp.height - position.y + PANEL_GAP),
          left: bubbleCenterX,
          pointerEvents: 'auto',
          position: 'fixed',
          transform: 'translateX(-50%)'
        }
      : side === 'below'
        ? {
            left: bubbleCenterX,
            pointerEvents: 'auto',
            position: 'fixed',
            top: Math.min(vp.height - companion.bubbleSize.h - 8, position.y + petH + PANEL_GAP),
            transform: 'translateX(-50%)'
          }
        : side === 'left'
          ? {
              pointerEvents: 'auto',
              position: 'fixed',
              right: Math.max(8, vp.width - position.x + PANEL_GAP),
              top: bubbleCenterY,
              transform: 'translateY(-50%)'
            }
          : {
              left: Math.min(vp.width - companion.bubbleSize.w - 8, position.x + petW + PANEL_GAP),
              pointerEvents: 'auto',
              position: 'fixed',
              top: bubbleCenterY,
              transform: 'translateY(-50%)'
            }

  const animClass =
    companion.clickExpression === 'dizzy'
      ? 'pet-anim-dizzy'
      : companion.clickExpression === 'attention'
        ? 'pet-anim-perk'
        : companion.petHopSeq > 0
          ? 'pet-anim-hop'
          : undefined

  return (
    <>
      <div
        className="[-webkit-app-region:no-drag]"
        data-slot="floating-pet"
        onDoubleClick={e => {
          e.preventDefault()
          e.stopPropagation()
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        ref={containerRef}
        style={{
          cursor: 'grab',
          left: position.x,
          pointerEvents: 'auto',
          position: 'fixed',
          top: position.y,
          touchAction: 'none',
          userSelect: 'none',
          zIndex: 60
        }}
      >
        <div
          aria-hidden
          style={{
            background: `radial-gradient(ellipse at center, rgba(0,0,0,${shadowAlpha}) 0%, rgba(0,0,0,0) 70%)`,
            bottom: -shadowH * 0.4,
            height: shadowH,
            left: '50%',
            pointerEvents: 'none',
            position: 'absolute',
            transform: 'translateX(-50%)',
            width: shadowW,
            zIndex: 0
          }}
        />
        <div className={animClass} style={{ lineHeight: 0, position: 'relative', zIndex: 1 }}>
          <div
            ref={spriteWrapRef}
            style={{
              lineHeight: 0,
              position: 'relative',
              transform: roamDir !== 0 ? (walk.mirror ? 'scaleX(-1)' : 'none') : facing(position.x, petW)
            }}
          >
            <PetSprite info={info} rowOverride={walk.row} />
          </div>
          <PetClickEffects expression={chatOpen ? null : companion.clickExpression} />
        </div>
        {/* Hearts puff off the pet; its celebrate ("yay"/jump) pose is driven by
            burstVibeHearts's router. */}
        <PetHeartField petH={petH} petW={petW} />
      </div>

      {(chatOpen || hasVisibleBubble) && (
        <div
          className="pet-px-root"
          data-dragging={draggingUi ? 'true' : 'false'}
          data-pet-style={petStyle}
          style={{
            inset: 0,
            pointerEvents: 'none',
            position: 'fixed',
            zIndex: 61
          }}
        >
          {chatOpen && layout && (
            <PetChatPanel
              chatDraft={companion.chatDraft}
              chatExpanded={companion.chatExpanded}
              chatMessages={chatMessages}
              greeting={companion.greeting}
              inlineError={companion.inlineError}
              inputRef={companion.chatInputRef}
              onChatDraftChange={companion.setChatDraft}
              onClose={handleCloseChat}
              onMinimize={handleMinimizeChat}
              onSend={companion.sendChat}
              onToggleExpand={companion.toggleExpand}
              optimisticUserText={companion.optimisticUserText}
              panelAnim={companion.panelAnim}
              petName={petName}
              petPending={companion.petPending}
              petStyle={petStyle}
              side={side}
              style={{
                left: layout.bounds.x + layout.boxLocalX,
                pointerEvents: 'auto',
                position: 'fixed',
                top: layout.bounds.y + layout.boxLocalY
              }}
              tailPx={layout.tailPx}
              threadRef={companion.threadRef}
            />
          )}

          {!chatOpen && hasVisibleBubble && (
            <div className="pet-px-bubble-slot" style={bubbleSlotStyle}>
              <PetBubble
                chatCue={companion.chatCue}
                chatCueMode={companion.clickExpression}
                exclaim={companion.hasUnreadAnswer}
                onChatCueClick={companion.openChatFromBubble}
                onChatCueHoverChange={companion.setChatCueHovered}
                onExclaimClick={companion.openChatFromBubble}
                onThinkingClick={companion.openChatFromBubble}
                petStyle={petStyle}
                showStatus={false}
                side={side}
                thinking={companion.petPending}
              />
            </div>
          )}
        </div>
      )}
    </>
  )
}
