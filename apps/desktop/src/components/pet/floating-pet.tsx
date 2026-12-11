import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { useRouteOverlayActive } from '@/app/hooks/use-route-overlay-active'
import { useWindowTopDragInset } from '@/app/shell/use-touch-titlebar'
import { PetHeartField } from '@/components/chat/vibe-hearts'
import { PetBubble } from '@/components/pet/pet-bubble'
import { persistString, storedString } from '@/lib/storage'
import { $changeEventsAvailable, $petChange } from '@/store/live-sync'
import {
  $petAtRest,
  $petInfo,
  $petProfile,
  $petRoam,
  $petRoamDir,
  clearPetUnread,
  hasPetSpriteForMeta,
  mergePetInfoMeta,
  type PetInfo,
  type PetInfoMeta,
  petProfile,
  setPetInfo
} from '@/store/pet'
import { resetPetGallery, setPetScale } from '@/store/pet-gallery'
import { $petOverlayActive, initPetOverlayBridge, popOutPet, restorePetOverlay } from '@/store/pet-overlay'
import { $gatewayState } from '@/store/session'
import { isSecondaryWindow } from '@/store/windows'
import { useTheme } from '@/themes/context'

import { clampPetPoint, loadPetPosition, PET_POSITION_KEY, type PetPoint } from './pet-bounds'
import { PET_STARTUP_RETRY_MS, petInfoPollIntervalMs } from './pet-info-poll'
import { PetSprite, roamWalkRow } from './pet-sprite'
import { spriteSolidAt } from './sprite-hit'
import { usePetRoam } from './use-pet-roam'
import { type PetZoomAnchor, usePetZoomGesture } from './use-pet-zoom-gesture'

// The sprite art faces left by default, so mirror it when the pet's center sits
// on the left half of the window — it always faces inward, toward the content.
function facing(leftX: number, petW: number): string {
  return leftX + petW / 2 < (window.innerWidth || 800) / 2 ? 'scaleX(-1)' : 'none'
}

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
  const roamEnabled = useStore($petRoam)
  const atRest = useStore($petAtRest)
  const roamDir = useStore($petRoamDir)
  const routeOverlayOpen = useRouteOverlayActive()
  // Native drag chrome (classic titlebar band / redesign rail-top strip). Electron hit-tests
  // app-region through stacking, so the pet must never sit behind it — clamp, don't just z-index.
  const topInset = useWindowTopDragInset()

  const [position, setPosition] = useState<PetPoint>(() => loadPetPosition(topInset))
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
  // state is only committed on release.
  const dragRef = useRef<{ dx: number; dy: number; x: number; y: number } | null>(null)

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

    // pet.changed is a refresh hint, never a verdict: its payload names no
    // profile (it describes the backend's own agent), while the pet follows the
    // open chat's agent, and a saved event outlives window-agent switches. The
    // pull below asks the shown agent; an unchanged revision still
    // short-circuits there via hasPetSpriteForMeta + mergePetInfoMeta.
    const pull = async () => {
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

    const pullIfVisible = () => {
      if (document.visibilityState === 'visible') {
        void pull()
      }
    }

    void pull()
    window.addEventListener('focus', pull)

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

        pullIfVisible()
      }, delay)
    )

    // Always keep a timer. Event-capable backends use the slow backstop (same
    // contract as cron/sessions in use-background-sync); legacy keeps the
    // historical fast-while-inactive cadence.
    const timer = window.setInterval(pullIfVisible, petInfoPollIntervalMs(changeEventsAvailable, active))

    return () => {
      cancelled = true
      window.removeEventListener('focus', pull)

      for (const id of startupRetryTimers) {
        window.clearTimeout(id)
      }

      window.clearInterval(timer)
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

    return () => window.removeEventListener('resize', reclamp)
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

  const onPointerDown = useCallback((e: { clientX: number; clientY: number; pointerId: number; shiftKey: boolean }) => {
    const el = containerRef.current

    if (!el) {
      return
    }

    const rect = el.getBoundingClientRect()

    // Shift-click pops the pet out into a free-floating desktop overlay (it can
    // leave the window and stays visible while Hermes is minimized) instead of
    // starting an in-window drag. Primary window only — the overlay is anchored
    // to it.
    if (e.shiftKey && !isSecondaryWindow()) {
      popOutPet({ height: rect.height, width: rect.width, x: rect.left, y: rect.top })

      return
    }

    dragRef.current = { dx: e.clientX - rect.left, dy: e.clientY - rect.top, x: rect.left, y: rect.top }
    el.style.cursor = 'grabbing'

    try {
      // The subtree is pointer-events: none, so this may throw. Window listeners
      // still drive the drag if capture is refused.
      el.setPointerCapture(e.pointerId)
    } catch {
      // ignore
    }
  }, [])

  const onPointerMove = useCallback(
    (e: { clientX: number; clientY: number }) => {
      const drag = dragRef.current
      const el = containerRef.current

      if (!drag || !el) {
        return
      }

      const next = clamp({ x: e.clientX - drag.dx, y: e.clientY - drag.dy })
      drag.x = next.x
      drag.y = next.y
      // Mutate the DOM directly — no setState, so no re-render while dragging. The
      // mirror follows the pointer across the midline for the same reason; it
      // rides the sprite wrapper so the bubble stays upright.
      el.style.left = `${next.x}px`
      el.style.top = `${next.y}px`

      if (spriteWrapRef.current) {
        spriteWrapRef.current.style.transform = facing(next.x, petW)
      }
    },
    [clamp, petW]
  )

  const onPointerUp = useCallback((e: { pointerId: number }) => {
    const drag = dragRef.current

    if (drag) {
      dragRef.current = null
      const committed = { x: drag.x, y: drag.y }
      setPosition(committed)
      persistString(PET_POSITION_KEY, JSON.stringify(committed))
    }

    const el = containerRef.current

    if (el) {
      el.style.cursor = 'grab'
      el.releasePointerCapture?.(e.pointerId)
    }
  }, [])

  // Alt+wheel over the pet resizes it (persisted via the same path as the
  // settings slider). Zoom toward the cursor — shift the top-left so the pixel
  // under the pointer stays put — so the pet grows in place instead of running
  // off. The reclamp effect (via `clamp`) still guarantees it stays on-screen.
  const onScale = useCallback(
    (next: number, { clientX, clientY, ratio }: PetZoomAnchor) => {
      setPetScale(requestGateway, next)
      setPosition(prev => {
        const at = clampPetPoint(
          clientX - (clientX - prev.x) * ratio,
          clientY - (clientY - prev.y) * ratio,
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

  const claimsPetWheel = useCallback((event: WheelEvent) => {
    const canvas = containerRef.current?.querySelector('canvas')

    return canvas instanceof HTMLCanvasElement && spriteSolidAt(canvas, event.clientX, event.clientY) === true
  }, [])

  usePetZoomGesture(containerRef, onScale, active && !overlayActive, claimsPetWheel)

  // The canvas is the full atlas cell, and a child with the default
  // `pointer-events: auto` is still a hit target when its parent is `none`.
  // Disarm the whole subtree so transparent padding cannot eat clicks, then
  // claim a press from the window only when the pixel under the cursor is solid.
  const petMounted = active && !overlayActive

  useLayoutEffect(() => {
    if (!petMounted) {
      return
    }

    const root = containerRef.current

    if (!root) {
      return
    }

    const disarm = () => {
      root.style.pointerEvents = 'none'
      root.querySelectorAll<HTMLElement>('*').forEach(node => {
        node.style.pointerEvents = 'none'
      })
    }

    disarm()
    const observer = new MutationObserver(disarm)
    observer.observe(root, { childList: true, subtree: true })

    return () => observer.disconnect()
  }, [petMounted])

  useEffect(() => {
    if (!petMounted) {
      return
    }

    const solidAt = (x: number, y: number) => {
      const canvas = containerRef.current?.querySelector('canvas')

      return canvas instanceof HTMLCanvasElement && spriteSolidAt(canvas, x, y) === true
    }

    let cursorOwned = false

    const setCursor = (value: string) => {
      if (value) {
        document.documentElement.style.cursor = value
        cursorOwned = true

        return
      }

      if (cursorOwned) {
        document.documentElement.style.cursor = ''
        cursorOwned = false
      }
    }

    const onDown = (event: PointerEvent) => {
      if (event.button !== 0 || !solidAt(event.clientX, event.clientY)) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      setCursor('grabbing')
      onPointerDown(event)
    }

    const onMove = (event: PointerEvent) => {
      if (dragRef.current) {
        onPointerMove(event)

        return
      }

      setCursor(solidAt(event.clientX, event.clientY) ? 'grab' : '')
    }

    const onUp = (event: PointerEvent) => {
      setCursor('')

      if (!dragRef.current) {
        return
      }

      onPointerUp(event)
    }

    window.addEventListener('pointerdown', onDown, true)
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)

    return () => {
      setCursor('')
      window.removeEventListener('pointerdown', onDown, true)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
  }, [petMounted, onPointerDown, onPointerMove, onPointerUp])

  // Commit a roamed-to position back to React state + storage when the wander
  // loop settles, so the inline style matches the DOM once the loop stops
  // driving it imperatively. Stable identity keeps the roam effect from
  // restarting every render.
  const commitRoamPosition = useCallback((point: PetPoint) => {
    setPosition(point)
    persistString(PET_POSITION_KEY, JSON.stringify(point))
  }, [])

  const isDragging = useCallback(() => dragRef.current !== null, [])

  // Roam only the in-window pet, only while it's idle (agent at rest) and not
  // popped out into the OS overlay. Activity pauses the wander; the pet reacts
  // in place, then resumes strolling when the turn ends.
  usePetRoam({
    commit: commitRoamPosition,
    containerRef,
    enabled: roamEnabled && active && !overlayActive && atRest,
    isInteracting: isDragging,
    loopMs: info.loopMs ?? 1100,
    overlayOpen: routeOverlayOpen,
    petH,
    petW,
    topInset
  })

  // While roaming, drive the directional run row + mirror from the travel
  // direction; at rest, fall back to the inward-facing static mascot.
  const walk = roamWalkRow(roamDir, info.stateRows)

  // While popped out, the desktop overlay window owns the mascot — hide the
  // in-window one so there aren't two.
  if (!info.enabled || !info.spritesheetBase64 || overlayActive) {
    return null
  }

  return (
    <div
      className="[-webkit-app-region:no-drag]"
      data-slot="floating-pet"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      ref={containerRef}
      style={{
        cursor: 'grab',
        left: position.x,
        pointerEvents: 'none',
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
      <div
        ref={spriteWrapRef}
        style={{
          lineHeight: 0,
          pointerEvents: 'none',
          position: 'relative',
          transform: roamDir !== 0 ? (walk.mirror ? 'scaleX(-1)' : 'none') : facing(position.x, petW),
          zIndex: 1
        }}
      >
        <PetSprite info={info} rowOverride={walk.row} />
      </div>
      {/* Hearts puff off the pet; its celebrate ("yay"/jump) pose is driven by
          burstVibeHearts's router. */}
      <PetHeartField petH={petH} petW={petW} />
      {/* Plugin lines (ctx.pet.say) float above the pet, upright (outside the
          mirrored sprite wrapper) and grown toward the window's middle so a pet
          parked at an edge never pushes its bubble off-screen. Core status
          lines stay in the pop-out overlay; in-window the app is the surface. */}
      <div
        style={{
          bottom: '100%',
          marginBottom: 4,
          pointerEvents: 'none',
          position: 'absolute',
          zIndex: 2,
          ...(position.x + petW / 2 < (window.innerWidth || 800) / 2 ? { left: 0 } : { right: 0 })
        }}
      >
        <PetBubble showStatus={false} />
      </div>
    </div>
  )
}
