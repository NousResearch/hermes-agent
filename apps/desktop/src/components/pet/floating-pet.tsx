import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { useOnProfileSwitch } from '@/app/hooks/use-on-profile-switch'
import { useRouteOverlayActive } from '@/app/hooks/use-route-overlay-active'
import { PetHeartField } from '@/components/chat/vibe-hearts'
import { PetBubble } from '@/components/pet/pet-bubble'
import { persistString, storedString } from '@/lib/storage'
import { $changeEventsAvailable, $petChange } from '@/store/live-sync'
import {
  $petAtRest,
  $petInfo,
  $petPosing,
  $petRoam,
  $petSpriteTarget,
  clearPetUnread,
  hasPetSpriteForMeta,
  mergePetInfoMeta,
  type PetInfo,
  type PetInfoMeta,
  petInteract,
  petMaps,
  petProfile,
  setPetHandling,
  setPetInfo
} from '@/store/pet'
import { resetPetGallery, setPetScale } from '@/store/pet-gallery'
import { $petOverlayActive, initPetOverlayBridge, popOutPet, restorePetOverlay } from '@/store/pet-overlay'
import { $gatewayState } from '@/store/session'
import { isSecondaryWindow } from '@/store/windows'
import { useTheme } from '@/themes/context'

import { animateDrop, dropTarget, isDragMove } from './pet-handling'
import { PET_STARTUP_RETRY_MS, petInfoPollIntervalMs } from './pet-info-poll'
import { mirrorToFace, type PetFacing } from './pet-rows'
import { PetSprite } from './pet-sprite'
import { walkableLedges } from './roam-geometry'
import { usePetRoam } from './use-pet-roam'
import { type PetZoomAnchor, usePetZoomGesture } from './use-pet-zoom-gesture'

// v2: positions are now top/left anchored (v1 stored bottom-anchored values,
// which dragged inverted). Bumping the key discards stale v1 coordinates.
const POSITION_KEY = 'hermes.desktop.pet-position.v2'

// Stand-in pet size for the pre-load clamp (real size flows in with `info`).
const NOMINAL_PET_PX = 96

interface Point {
  x: number
  y: number
}

// Keep a w×h box fully inside the viewport. Pre-pet-load callers pass a nominal
// size; the live size flows in once `info` arrives.
function clampPoint(x: number, y: number, w: number, h: number): Point {
  return {
    x: Math.min(Math.max(0, x), Math.max(0, (window.innerWidth || 800) - w)),
    y: Math.min(Math.max(0, y), Math.max(0, (window.innerHeight || 600) - h))
  }
}

// At rest the pet looks inward, toward the content: right from the left half of
// the window, left from the right half, mirrored from the art's own `facing`.
function facing(leftX: number, petW: number, art?: PetFacing): string {
  return mirrorToFace(leftX + petW / 2 < (window.innerWidth || 800) / 2 ? 1 : -1, art) ? 'scaleX(-1)' : 'none'
}

function loadPosition(): Point {
  try {
    const raw = storedString(POSITION_KEY)

    if (raw) {
      const parsed = JSON.parse(raw) as Point

      if (typeof parsed.x === 'number' && typeof parsed.y === 'number') {
        return clampPoint(parsed.x, parsed.y, NOMINAL_PET_PX, NOMINAL_PET_PX)
      }
    }
  } catch {
    // fall through to default
  }

  // Default: lower-left corner (top/left anchored).
  return clampPoint(24, (window.innerHeight || 600) - 220, NOMINAL_PET_PX, NOMINAL_PET_PX)
}

// The travel facing of what the sprite draws (undefined at rest); a primitive, so it re-renders only on a flip.
const $travelMirror = computed($petSpriteTarget, target => target.mirror)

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
  const { resolvedMode } = useTheme()
  const gatewayState = useStore($gatewayState)
  const info = useStore($petInfo)
  const changeEventsAvailable = useStore($changeEventsAvailable)
  const petChange = useStore($petChange)
  const overlayActive = useStore($petOverlayActive)
  const roamEnabled = useStore($petRoam)
  const atRest = useStore($petAtRest)
  const travelMirror = useStore($travelMirror)
  const routeOverlayOpen = useRouteOverlayActive()

  const [position, setPosition] = useState<Point>(loadPosition)
  const containerRef = useRef<HTMLDivElement | null>(null)
  // The facing mirror lives on the sprite wrapper, not the container, so the
  // speech bubble (a container child) never renders flipped/backwards.
  const spriteWrapRef = useRef<HTMLDivElement | null>(null)
  const petW = (info.frameW ?? 192) * (info.scale ?? 0.33)
  const artFacing = info.behaviors?.facing
  const petH = (info.frameH ?? 208) * (info.scale ?? 0.33)
  // Soft contact shadow, sized off the pet so every scale/species grounds the
  // same way (cf. lairp's per-actor feet ellipse). Lighter on light backgrounds.
  const shadowW = Math.round(petW * 0.55)
  const shadowH = Math.max(3, Math.round(shadowW * 0.28))
  const shadowAlpha = resolvedMode === 'light' ? 0.2 : 0.55

  // Live press: pointer → element top-left offset, the press point, and the
  // position to commit. Drag updates the DOM directly to avoid a React
  // re-render (and canvas reflow) per pointermove — state is only committed on
  // release. `carried` flips once the pointer passes the drag threshold; until
  // then the press is a poke.
  const dragRef = useRef<{
    carried: boolean
    dx: number
    dy: number
    startX: number
    startY: number
    x: number
    y: number
  } | null>(null)

  // Cancels the in-flight drop fall (caught mid-air, unmount).
  const dropRef = useRef<(() => void) | null>(null)
  const loopMs = info.loopMs ?? 1100

  // Keep the *whole* pet on-screen at its current size, so growing it near an
  // edge can't leave the window cropping it. Shared by drag + the reclamp effect.
  const clamp = useCallback(({ x, y }: Point): Point => clampPoint(x, y, petW, petH), [petW, petH])

  // Fetch pet.info on connect. pet.changed re-runs this effect when the
  // signature moves; a slow backstop covers silent seed + cold-start races.
  // Older backends (no change_events) keep the legacy fast-while-inactive poll.
  const active = info.enabled && Boolean(info.spritesheetBase64)
  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    let cancelled = false

    // pet.changed already carries the meta payload — an enabled=false
    // broadcast clears the mascot with zero round-trips, and an unchanged
    // revision (scale-only move still changes the sig) short-circuits below
    // via hasPetSpriteForMeta + mergePetInfoMeta.
    if (changeEventsAvailable && petChange.tick > 0 && petChange.meta?.enabled === false) {
      setPetInfo({ enabled: false })

      return
    }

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
  }, [gatewayState, active, changeEventsAvailable, petChange, requestGateway])

  // Pets are per-profile. When the active profile changes, drop the previous
  // profile's mascot + gallery cache so the poll above refetches the new
  // profile's pet (its config + pets dir resolve per-profile on the backend).
  useOnProfileSwitch(() => {
    setPetInfo({ enabled: false })
    resetPetGallery()
  })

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
  // eslint-disable-next-line no-restricted-syntax -- legitimate non-atom ref write (see eslint rule comment)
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

        persistString(POSITION_KEY, JSON.stringify(next))

        return next
      })

    reclamp()
    window.addEventListener('resize', reclamp)

    return () => window.removeEventListener('resize', reclamp)
  }, [clamp])

  // Commit a position the DOM was driven to imperatively (drag release, a
  // landing, the wander settling) back to React state + storage, so the inline
  // style matches. Stable identity keeps the roam effect from restarting every
  // render.
  const commitPosition = useCallback((point: Point) => {
    setPosition(point)
    persistString(POSITION_KEY, JSON.stringify(point))
  }, [])

  // Never leave a fall running or a handling row stuck after the pet goes away.
  useEffect(
    () => () => {
      dropRef.current?.()
      setPetHandling(null)
    },
    []
  )

  const onPointerDown = useCallback(
    (e: React.PointerEvent) => {
      const el = containerRef.current

      if (!el) {
        return
      }

      const rect = el.getBoundingClientRect()

      // Caught mid-fall: the drop stops where the pet is now.
      if (dropRef.current) {
        dropRef.current()
        dropRef.current = null
        setPetHandling(null)
        commitPosition({ x: rect.left, y: rect.top })
      }

      // Shift-click pops the pet out into a free-floating desktop overlay (it can
      // leave the window and stays visible while Hermes is minimized) instead of
      // starting an in-window drag. Primary window only — the overlay is anchored
      // to it.
      if (e.shiftKey && !isSecondaryWindow()) {
        popOutPet({ height: rect.height, width: rect.width, x: rect.left, y: rect.top })

        return
      }

      dragRef.current = {
        carried: false,
        dx: e.clientX - rect.left,
        dy: e.clientY - rect.top,
        startX: e.clientX,
        startY: e.clientY,
        x: rect.left,
        y: rect.top
      }
      el.setPointerCapture(e.pointerId)
      el.style.cursor = 'grabbing'
    },
    [commitPosition]
  )

  const onPointerMove = useCallback(
    (e: React.PointerEvent) => {
      const drag = dragRef.current
      const el = containerRef.current

      if (!drag || !el) {
        return
      }

      if (!drag.carried) {
        if (!isDragMove(e.clientX - drag.startX, e.clientY - drag.startY)) {
          return
        }

        drag.carried = true
        petInteract('pickup')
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
        spriteWrapRef.current.style.transform = facing(next.x, petW, artFacing)
      }
    },
    [clamp, petW, artFacing]
  )

  const onPointerUp = useCallback(
    (e: React.PointerEvent) => {
      const drag = dragRef.current
      const el = containerRef.current
      dragRef.current = null

      if (el) {
        el.style.cursor = 'grab'
        el.releasePointerCapture?.(e.pointerId)
      }

      if (!drag || !el) {
        return
      }

      // A press that never left the threshold is a click on the pet, not a drop;
      // a cancelled one (OS gesture, capture lost) is neither.
      if (!drag.carried) {
        if (e.type === 'pointercancel') {
          return
        }

        petInteract('poke')

        return
      }

      const dropped = { x: drag.x, y: drag.y }
      commitPosition(dropped)

      // Gravity is opt-in: only a pet that maps `fall` drops; otherwise it stays where it was released.
      const ground = petMaps('fall')
        ? dropTarget(walkableLedges(petW, petH, routeOverlayOpen), dropped.x, dropped.y, petH)
        : null

      petInteract('drop', ground === null ? null : 'fall')

      if (ground !== null) {
        dropRef.current = animateDrop(el, dropped.y, ground, () => {
          dropRef.current = null
          commitPosition({ x: dropped.x, y: ground })
          petInteract('land')
        })
      }
    },
    [commitPosition, petH, petW, routeOverlayOpen]
  )

  // Alt+wheel over the pet resizes it (persisted via the same path as the
  // settings slider). Zoom toward the cursor — shift the top-left so the pixel
  // under the pointer stays put — so the pet grows in place instead of running
  // off. The reclamp effect (via `clamp`) still guarantees it stays on-screen.
  const onScale = useCallback(
    (next: number, { clientX, clientY, ratio }: PetZoomAnchor) => {
      setPetScale(requestGateway, next)
      setPosition(prev => {
        const at = clampPoint(
          clientX - (clientX - prev.x) * ratio,
          clientY - (clientY - prev.y) * ratio,
          (info.frameW ?? 192) * next,
          (info.frameH ?? 208) * next
        )

        persistString(POSITION_KEY, JSON.stringify(at))

        return at
      })
    },
    [requestGateway, info.frameW, info.frameH]
  )

  usePetZoomGesture(containerRef, onScale, active && !overlayActive)

  // The wander yields while the user presses or handles the pet, or a reaction
  // plays: the sprite drops its walk row then, so moving would slide the pet.
  const isHandling = useCallback(() => dragRef.current !== null || $petPosing.get(), [])

  // Roam only the in-window pet, only while it's idle (agent at rest) and not
  // popped out into the OS overlay. Activity pauses the wander; the pet reacts
  // in place, then resumes strolling when the turn ends.
  usePetRoam({
    commit: commitPosition,
    containerRef,
    enabled: roamEnabled && active && !overlayActive && atRest,
    isInteracting: isHandling,
    loopMs,
    overlayOpen: routeOverlayOpen,
    petH,
    petW
  })

  // While popped out, the desktop overlay window owns the mascot — hide the
  // in-window one so there aren't two.
  if (!info.enabled || !info.spritesheetBase64 || overlayActive) {
    return null
  }

  return (
    <div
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
          // Travelling, the resolved target says which way the drawn row faces; at rest it faces inward.
          transform: travelMirror === undefined ? facing(position.x, petW, artFacing) : travelMirror ? 'scaleX(-1)' : 'none',
          zIndex: 1
        }}
      >
        <PetSprite info={info} />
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
