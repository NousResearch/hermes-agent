import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { useRouteOverlayActive } from '@/app/hooks/use-route-overlay-active'
import { useWindowTopDragInset } from '@/app/shell/use-touch-titlebar'
import { PetHeartField } from '@/components/chat/vibe-hearts'
import { PetBubble } from '@/components/pet/pet-bubble'
import { browserUiScale, layoutRect, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { persistString, storedString } from '@/lib/storage'
import { $changeEventsAvailable, $petChange } from '@/store/live-sync'
import {
  $petAtRest,
  $petInfo,
  $petModel,
  $petProfile,
  $petRoam,
  $petRoamDir,
  activatePetModel,
  clearPetUnread,
  hasPetRendererForMeta,
  mergePetInfoMeta,
  petFrameWidth,
  type PetInfo,
  type PetInfoMeta,
  petProfile,
  setPetInfo,
  setPetModel
} from '@/store/pet'
import { resetPetGallery, setPetScale } from '@/store/pet-gallery'
import { $petOverlayActive, initPetOverlayBridge, popOutPet, restorePetOverlay } from '@/store/pet-overlay'
import { $onBattery } from '@/store/power'
import { $connection, $gatewayState } from '@/store/session'
import { isSecondaryWindow } from '@/store/windows'
import { useTheme } from '@/themes/context'

import { clampPetPoint, loadPetPosition, PET_POSITION_KEY, type PetPoint, petViewport } from './pet-bounds'
import { PET_FOCUS_MIN_GAP_MS, PET_STARTUP_RETRY_MS, petInfoPollIntervalMs } from './pet-info-poll'
import { PetSprite, roamWalkRow } from './pet-sprite'
import { PetVrm } from './pet-vrm'
import { createPetDragMotion } from './pet-vrm-animation'
import { usePetRoam } from './use-pet-roam'
import { type PetZoomAnchor, usePetZoomGesture } from './use-pet-zoom-gesture'

// The sprite art faces left by default, so mirror it when the pet's center sits
// on the left half of the window — it always faces inward, toward the content.
function facing(leftX: number, petW: number): string {
  return leftX + petW / 2 < petViewport().width / 2 ? 'scaleX(-1)' : 'none'
}

function petOwnerKey(connection: ReturnType<typeof $connection.get>, profile: string): string {
  return `${connection?.connectionId ?? connection?.mode ?? 'local'}:${profile}`
}

// Pets already fetched for other backend/profile owners swap in immediately;
// the pull below still validates cached metadata before trusting it.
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
  const connection = useStore($connection)
  const modelOwner = petOwnerKey(connection, petKey)
  const { resolvedMode } = useTheme()
  const gatewayState = useStore($gatewayState)
  const info = useStore($petInfo)
  const model = useStore($petModel)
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
  const frameWidth = petFrameWidth(info)
  const petW = frameWidth * (info.scale ?? 0.33)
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
  const dragMotion = useRef(createPetDragMotion()).current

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
  const active = info.enabled && (info.renderer === 'vrm' ? Boolean(info.modelRevision) : Boolean(info.spritesheetBase64))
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

            const heldModel = $petModel.get()
            const modelLoaded = Boolean(
              heldModel && heldModel.profile === modelOwner && heldModel.modelRevision === meta.modelRevision
            )

            if (hasPetRendererForMeta(current, meta, modelLoaded)) {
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
        const knownRevision = held.enabled && held.renderer !== 'vrm' && held.spritesheetBase64 ? held.spritesheetRevision : undefined

        const next = await requestGateway<PetInfo & { spritesheetUnchanged?: boolean }>('pet.info', {
          knownRevision,
          profile: petProfile()
        })

        if (!cancelled && next) {
          const current = $petInfo.get()

          if (next.enabled && next.renderer !== 'vrm' && next.spritesheetUnchanged && !next.spritesheetBase64) {
            // Gateway confirmed our held sheet is current; keep the bytes.
            next.spritesheetBase64 = current.spritesheetBase64
          }

          if (
            next.enabled &&
            current.enabled &&
            current.slug === next.slug &&
            current.displayName === next.displayName &&
            current.scale === next.scale &&
            (current.renderer ?? 'sprite') === (next.renderer ?? 'sprite') &&
            current.spritesheetRevision === next.spritesheetRevision &&
            current.modelRevision === next.modelRevision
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

        if (current.enabled && (current.renderer === 'vrm' ? current.modelRevision : current.spritesheetBase64)) {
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
  }, [gatewayState, active, changeEventsAvailable, petChange, petKey, modelOwner, requestGateway])

  useEffect(() => {
    if (!info.enabled || info.renderer !== 'vrm' || !info.modelRevision) {
      activatePetModel(modelOwner)

      return
    }

    const owner = modelOwner
    const cached = activatePetModel(owner, info.modelRevision)

    if (cached || gatewayState !== 'open') {
      return
    }

    let cancelled = false
    let retryTimer: number | undefined
    let retryAttempt = 0

    const fetchModel = async () => {
      try {
        const result = await requestGateway<{
          modelBase64: string
          modelRevision: string
          mime: 'model/gltf-binary'
        }>('pet.model', { profile: petProfile() })

        if (cancelled || modelOwner !== owner) {
          return
        }

        if (!result || result.modelRevision !== info.modelRevision || $petInfo.get().modelRevision !== result.modelRevision) {
          throw new Error('VRM model revision changed before delivery completed')
        }

        setPetModel(owner, result)
      } catch (error) {
        if (cancelled) {
          return
        }

        console.warn('Could not load active VRM pet model', error)
        retryTimer = window.setTimeout(() => void fetchModel(), Math.min(30_000, 1_000 * 2 ** retryAttempt))
        retryAttempt += 1
      }
    }

    void fetchModel()

    return () => {
      cancelled = true
      if (retryTimer !== undefined) {
        window.clearTimeout(retryTimer)
      }
    }
  }, [gatewayState, info.enabled, info.modelRevision, info.renderer, modelOwner, petKey, requestGateway])

  // Cache pets per backend connection and profile: two backends can have
  // different pets with the same profile name and revision.
  useEffect(() => {
    let previousOwner = petOwnerKey($connection.get(), $petProfile.get())

    const onOwnerChange = () => {
      const nextOwner = petOwnerKey($connection.get(), $petProfile.get())

      if (previousOwner === nextOwner) {
        return
      }

      const held = $petInfo.get()

      if (held.enabled && (held.spritesheetBase64 || held.renderer === 'vrm')) {
        petInfoByProfile.set(previousOwner, held)
      }

      setPetInfo(petInfoByProfile.get(nextOwner) ?? { enabled: false })
      previousOwner = nextOwner
      resetPetGallery()
    }

    const stopProfile = $petProfile.subscribe(onOwnerChange)
    const stopConnection = $connection.subscribe(onOwnerChange)

    return () => {
      stopProfile()
      stopConnection()
    }
  }, [])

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

    // Shift-click pops the pet out into a free-floating desktop overlay (it can
    // leave the window and stays visible while Hermes is minimized) instead of
    // starting an in-window drag. Primary window only — the overlay is anchored
    // to it.
    if (e.shiftKey && !isSecondaryWindow()) {
      popOutPet({ height: rect.height, width: rect.width, x: rect.left, y: rect.top })

      return
    }

    dragRef.current = { dx: pointerX - rect.left, dy: pointerY - rect.top, x: rect.left, y: rect.top }
    dragMotion.begin(rect.left, rect.top, performance.now())
    el.setPointerCapture(e.pointerId)
    el.style.cursor = 'grabbing'
  }, [dragMotion])

  const onPointerMove = useCallback(
    (e: React.PointerEvent) => {
      const drag = dragRef.current
      const el = containerRef.current

      if (!drag || !el) {
        return
      }

      const scale = browserUiScale(el)
      const next = clamp({ x: e.clientX / scale - drag.dx, y: e.clientY / scale - drag.dy })
      dragMotion.move(next.x, next.y, performance.now())
      drag.x = next.x
      drag.y = next.y
      // Mutate the DOM directly — no setState, so no re-render while dragging. The
      // mirror follows the pointer across the midline for the same reason; it
      // rides the sprite wrapper so the bubble stays upright.
      el.style.left = `${next.x}px`
      el.style.top = `${next.y}px`

      if (spriteWrapRef.current && info.renderer !== 'vrm') {
        spriteWrapRef.current.style.transform = facing(next.x, petW)
      }
    },
    [clamp, dragMotion, info.renderer, petW]
  )

  const onPointerUp = useCallback((e: React.PointerEvent) => {
    const drag = dragRef.current
    dragMotion.end()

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
  }, [dragMotion])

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
          frameWidth * next,
          (info.frameH ?? 208) * next,
          topInset
        )

        persistString(PET_POSITION_KEY, JSON.stringify(at))

        return at
      })
    },
    [requestGateway, frameWidth, info.frameH, topInset]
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
  if (!info.enabled || !(info.renderer === 'vrm' ? info.modelRevision : info.spritesheetBase64) || overlayActive) {
    return null
  }

  return (
    <div
      className="[-webkit-app-region:no-drag]"
      data-slot="floating-pet"
      onLostPointerCapture={() => {
        dragMotion.end()
        const drag = dragRef.current
        dragRef.current = null
        if (drag) {
          const committed = { x: drag.x, y: drag.y }
          setPosition(committed)
          persistString(PET_POSITION_KEY, JSON.stringify(committed))
          if (containerRef.current) {
            containerRef.current.style.cursor = 'grab'
          }
        }
      }}
      onPointerCancel={onPointerUp}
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
      <div
        ref={spriteWrapRef}
        style={{
          lineHeight: 0,
          position: 'relative',
          transform: info.renderer === 'vrm' ? 'none' : roamDir !== 0 ? (walk.mirror ? 'scaleX(-1)' : 'none') : facing(position.x, petW),
          zIndex: 1
        }}
      >
        {info.renderer === 'vrm' ? <PetVrm dragMotion={dragMotion} info={info} model={model} /> : <PetSprite info={info} rowOverride={walk.row} />}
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
          ...(position.x + petW / 2 < petViewport().width / 2 ? { left: 0 } : { right: 0 })
        }}
      >
        <PetBubble showStatus={false} />
      </div>
    </div>
  )
}
