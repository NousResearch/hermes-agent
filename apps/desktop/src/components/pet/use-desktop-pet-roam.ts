import { type MutableRefObject, useEffect, useRef, useState } from 'react'

import { $petRoamDir } from '@/store/pet'
import type { PetRoamScope } from '@/store/pet'

import { chooseMove, dwellMs, PAUSE_DWELL } from './roam-behavior'
import { areaIndexFor, petBoundsIn, planHop, planStroll, type Rect, type RoamLeg } from './roam-desktop'

// Foot-sync stride matching `use-pet-roam.ts`: advance 0.8 body-widths per loop
// so the pet's legs match its travel speed with zero moonwalking.
const STRIDE_PER_LOOP = 0.8
// Parabolic hop duration and peak arc height (px).
const HOP_DUR_MS = 460
const HOP_ARC_MIN_PX = 26
const HOP_ARC_MAX_PX = 44
// Downward acceleration for falls when dropped in mid-air — matches `use-pet-roam.ts`.
const GRAVITY_PX_S2 = 5200
// Tiny settle after a drag release before gravity takes over, so dropping in
// mid-air snaps down promptly instead of hanging for a full rest beat.
const DROP_SETTLE_MS = 90
// Cap dt so throttled frames never teleport the pet.
const MAX_DT_S = 0.05
// Chance during a rest beat to glance the opposite direction (curious critter).
const GLANCE_CHANCE = 0.25

export interface DesktopPetRoamOptions {
  /** True only while the pet may autonomously move (idle, not dragging, no chat/bubble). */
  enabled: boolean
  /**
   * Where the pet may roam: the whole desktop (every monitor's work area) or only
   * the Hermes window. The hook itself is scope-agnostic — `readAreas` decides
   * which rectangles are wanderable; `scope` only gates multi-monitor crossing.
   */
  scope: PetRoamScope
  petW: number
  petH: number
  petEdgePad: number
  loopMs: number
  /**
   * Wanderable rectangles in absolute screen DIPs, read fresh at every beat so a
   * moved/resized/minimized Hermes window or a plugged monitor is picked up with
   * no polling. An empty list pauses roaming for that beat.
   */
  readAreas: (scope: PetRoamScope) => Promise<Rect[]>
  petScreenRef: MutableRefObject<{ x: number; y: number } | null>
  /** When false (e.g. chatbox/bubble open during a post-drag drop), gravity fall
   *  finishes smoothly while autonomous strolls/hops stay paused. Defaults true. */
  allowWander?: boolean
  /** Optional custom bounds handler so the overlay can keep an open chatbox +
   *  speech tail aligned with the pet while it falls. Return true if handled. */
  onPushBounds?: (pos: { x: number; y: number }, persist: boolean) => boolean
  /** Fires once the post-drag drop check has landed (or confirmed already grounded). */
  onDropSettled?: () => void
}

export interface DesktopPetRoamResult {
  /** 'jump' during parabolic hops so `<PetSprite>` plays the avatar's jump row. */
  roamPose: 'jump' | null
  /** Facing mirror override when glancing around during a loaf beat. */
  glanceMirror: boolean | null
}

/**
 * Brings the original Hermes ambient roam (`roam-behavior.ts` decisions +
 * `use-pet-roam.ts` feel) to the popped-out pet, in desktop coordinates:
 *
 *  - **Loaf, don't pace:** exponential dwell times (`PAUSE_DWELL`) + `REST_CHANCE`,
 *    no RAF while resting (0% idle CPU).
 *  - **Strolls & hops** via `roam-desktop.ts` (`pickStrollTarget` underneath).
 *  - **Multi-monitor:** a desktop-scope stroll may walk to a shared monitor edge
 *    and leap onto the neighbour.
 *  - **Window-only:** the same loop bounded to the Hermes window rectangle;
 *    returns the pet into it if it was dragged out or the window moved.
 *  - **Pauses on interaction:** `enabled` going false (drag, click, chat, bubble)
 *    cancels the timers/RAF; re-enabling starts a fresh dwell, so roaming
 *    resumes by itself after the user lets go.
 *  - Never flips `$petState` to `'run'` (which would raise the "working…" bubble).
 */
export function useDesktopPetRoam({
  enabled,
  scope,
  petW,
  petH,
  petEdgePad,
  loopMs,
  readAreas,
  petScreenRef,
  allowWander = true,
  onPushBounds,
  onDropSettled
}: DesktopPetRoamOptions): DesktopPetRoamResult {
  const [roamPose, setRoamPose] = useState<'jump' | null>(null)
  const [glanceMirror, setGlanceMirror] = useState<boolean | null>(null)
  const allowWanderRef = useRef(allowWander)
  allowWanderRef.current = allowWander
  const onPushBoundsRef = useRef(onPushBounds)
  onPushBoundsRef.current = onPushBounds
  const onDropSettledRef = useRef(onDropSettled)
  onDropSettledRef.current = onDropSettled

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (tracks live screen coordinates)
  useEffect(() => {
    if (!enabled) {
      $petRoamDir.set(0)
      setRoamPose(null)
      setGlanceMirror(null)

      return
    }

    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      return
    }

    let cancelled = false
    let dwellTimer: ReturnType<typeof setTimeout> | null = null
    let rafId = 0
    let lastAreas: Rect[] = []

    const tightW = Math.max(80, petW + petEdgePad * 2)
    const tightH = Math.max(80, petH + petEdgePad * 2)
    const localX = Math.round((tightW - petW) / 2)
    const localY = Math.round((tightH - petH) / 2)
    const walkSpeedPxS = (petW * STRIDE_PER_LOOP) / (loopMs / 1000)

    const pushBounds = (x: number, y: number, persist = false) => {
      const rx = Math.round(x)
      const ry = Math.round(y)
      petScreenRef.current = { x: rx, y: ry }

      if (onPushBoundsRef.current?.({ x: rx, y: ry }, persist)) {
        return
      }

      const bounds = {
        x: Math.round(rx - localX),
        y: Math.round(ry - localY),
        width: tightW,
        height: tightH,
        petRect: { x: localX, y: localY, width: petW, height: petH }
      }

      window.hermesDesktop?.petOverlay?.setBounds(bounds)

      if (persist) {
        window.hermesDesktop?.petOverlay?.control({ bounds, type: 'bounds' })
      }
    }

    // Where the pet really is right now: prefer the authoritative pet screen
    // coordinates (accurate even while the window is expanded for chat/bubbles),
    // falling back to the tight window origin + sprite offset on first boot.
    const livePosition = () => {
      const known = petScreenRef.current

      if (known) {
        return { x: Math.round(known.x), y: Math.round(known.y) }
      }

      return {
        x: Math.round(window.screenX + localX),
        y: Math.round(window.screenY + localY)
      }
    }

    const scheduleBeat = () => {
      if (cancelled) {
        return
      }

      dwellTimer = setTimeout(() => void runBeat(), dwellMs(PAUSE_DWELL))
    }

    const startWalk = (fromX: number, fromY: number, targetX: number, targetY: number, done: () => void) => {
      let x = fromX
      let y = fromY
      let lastTs = performance.now()
      let lastWinX = Math.round(x - localX)
      let lastWinY = Math.round(y - localY)

      setGlanceMirror(null)
      setRoamPose(null)
      $petRoamDir.set(targetX >= x ? 1 : -1)

      const step = (now: number) => {
        if (cancelled) {
          return
        }

        const dt = Math.min(MAX_DT_S, Math.max(0, (now - lastTs) / 1000))
        lastTs = now

        const dx = targetX - x
        const dy = targetY - y
        const rem = Math.hypot(dx, dy)
        const advance = walkSpeedPxS * dt

        if (rem <= advance || rem < 1.5) {
          pushBounds(targetX, targetY, true)
          $petRoamDir.set(0)
          done()

          return
        }

        x += (dx / rem) * advance
        y += (dy / rem) * advance
        petScreenRef.current = { x: Math.round(x), y: Math.round(y) }

        const nextWinX = Math.round(x - localX)
        const nextWinY = Math.round(y - localY)

        if (nextWinX !== lastWinX || nextWinY !== lastWinY) {
          lastWinX = nextWinX
          lastWinY = nextWinY
          pushBounds(x, y, false)
        }

        rafId = requestAnimationFrame(step)
      }

      rafId = requestAnimationFrame(step)
    }

    const startHop = (fromX: number, fromY: number, targetX: number, targetY: number, minY: number, done: () => void) => {
      const startTs = performance.now()
      const arcHeight = HOP_ARC_MIN_PX + Math.random() * (HOP_ARC_MAX_PX - HOP_ARC_MIN_PX)
      const floorY = Math.min(fromY, targetY)
      let lastWinX = Math.round(fromX - localX)
      let lastWinY = Math.round(fromY - localY)

      setGlanceMirror(null)
      setRoamPose('jump')
      $petRoamDir.set(targetX >= fromX ? 1 : -1)

      const step = (now: number) => {
        if (cancelled) {
          return
        }

        const t = Math.min(1, (now - startTs) / HOP_DUR_MS)
        // Smooth ease-out horizontal travel + parabolic vertical hop arc.
        const easeX = 1 - (1 - t) ** 2
        const x = fromX + (targetX - fromX) * easeX
        const baseY = fromY + (targetY - fromY) * t
        const y = Math.max(minY, floorY - arcHeight, baseY - Math.sin(Math.PI * t) * arcHeight)

        if (t >= 1) {
          pushBounds(targetX, targetY, true)
          setRoamPose(null)
          $petRoamDir.set(0)
          done()

          return
        }

        petScreenRef.current = { x: Math.round(x), y: Math.round(y) }

        const nextWinX = Math.round(x - localX)
        const nextWinY = Math.round(y - localY)

        if (nextWinX !== lastWinX || nextWinY !== lastWinY) {
          lastWinX = nextWinX
          lastWinY = nextWinY
          pushBounds(x, y, false)
        }

        rafId = requestAnimationFrame(step)
      }

      rafId = requestAnimationFrame(step)
    }

    const startFall = (fromX: number, fromY: number, floorY: number, done: () => void) => {
      let y = fromY
      let vy = 0
      let lastTs = performance.now()
      let lastWinY = Math.round(y - localY)

      setGlanceMirror(null)
      setRoamPose('jump')
      $petRoamDir.set(0)

      const step = (now: number) => {
        if (cancelled) {
          return
        }

        const dt = Math.min(MAX_DT_S, Math.max(0, (now - lastTs) / 1000))
        lastTs = now
        vy += GRAVITY_PX_S2 * dt
        y = Math.min(floorY, y + vy * dt)

        if (y >= floorY - 0.5) {
          pushBounds(fromX, floorY, true)
          setRoamPose(null)
          done()

          return
        }

        petScreenRef.current = { x: Math.round(fromX), y: Math.round(y) }
        const nextWinY = Math.round(y - localY)

        if (nextWinY !== lastWinY) {
          lastWinY = nextWinY
          pushBounds(fromX, y, false)
        }

        rafId = requestAnimationFrame(step)
      }

      rafId = requestAnimationFrame(step)
    }

    // Highest the arc may go: the top of the area the hop starts in (never out of the Hermes window / off the monitor).
    const hopCeiling = (x: number, y: number) => {
      const i = areaIndexFor(lastAreas, { x, y }, petW, petH)

      return i < 0 ? y : petBoundsIn(lastAreas[i], petW, petH).minY
    }

    // Run legs one after another; each leg hands off to the next, the last
    // schedules the following rest beat.
    const runLegs = (legs: RoamLeg[], from: { x: number; y: number }) => {
      const [leg, ...rest] = legs

      if (!leg || cancelled) {
        scheduleBeat()

        return
      }

      const next = () => runLegs(rest, { x: leg.x, y: leg.y })

      if (leg.kind === 'leap') {
        startHop(from.x, from.y, leg.x, leg.y, hopCeiling(from.x, from.y), next)
      } else {
        startWalk(from.x, from.y, leg.x, leg.y, next)
      }
    }

    const runBeat = async () => {
      if (cancelled) {
        return
      }

      if (!allowWanderRef.current) {
        scheduleBeat()

        return
      }

      let areas: Rect[] = []

      try {
        areas = await readAreas(scope)
      } catch {
        areas = []
      }

      lastAreas = areas

      // Re-check after the async read: a drag/chat/click may have disabled us.
      if (cancelled) {
        return
      }

      // No area to roam (Hermes window minimized / hidden, no displays): stay put.
      if (!areas.length) {
        scheduleBeat()

        return
      }

      const from = livePosition()
      petScreenRef.current = from

      // A pet outside every wanderable area (dragged out of the Hermes window,
      // window moved/restored elsewhere) is always brought back first — whatever
      // the dice say — so window-only roaming can never leave the window.
      const homeLegs = planStroll(areas, from, petW, petH, { allowCross: false, rng: () => 1 })
      const outside = homeLegs.length === 1 && Math.abs(homeLegs[0].x - from.x) + Math.abs(homeLegs[0].y - from.y) > 1

      const move = chooseMove(true)

      if (move === 'rest' && !outside) {
        // Occasional curious look-around while loafing.
        if (Math.random() < GLANCE_CHANCE) {
          setGlanceMirror(prev => (prev === null ? Math.random() < 0.5 : !prev))
        }

        scheduleBeat()

        return
      }

      if (move === 'hop' && !outside) {
        const target = planHop(areas, from, petW, petH)

        if (target) {
          runLegs([{ kind: 'leap', ...target }], from)

          return
        }
      }

      const legs = planStroll(areas, from, petW, petH, { allowCross: scope === 'desktop' })

      if (!legs.length) {
        scheduleBeat()

        return
      }

      runLegs(legs, from)
    }

    // Right after mount / drag release, drop to the floor if hovering in mid-air.
    const dropCheck = async () => {
      if (cancelled) {
        return
      }

      let areas: Rect[] = []

      try {
        areas = await readAreas(scope)
      } catch {
        areas = []
      }

      lastAreas = areas

      if (cancelled) {
        return
      }

      const finishDrop = () => {
        onDropSettledRef.current?.()

        if (allowWanderRef.current) {
          scheduleBeat()
        }
      }

      if (!areas.length) {
        finishDrop()

        return
      }

      const from = livePosition()
      petScreenRef.current = from
      const cur = areaIndexFor(areas, from, petW, petH)

      if (cur >= 0) {
        const bounds = petBoundsIn(areas[cur], petW, petH)

        if (from.y < bounds.maxY - 2) {
          startFall(from.x, from.y, bounds.maxY, finishDrop)

          return
        }
      }

      finishDrop()
    }

    dwellTimer = setTimeout(() => void dropCheck(), DROP_SETTLE_MS)

    return () => {
      cancelled = true

      if (dwellTimer) {
        clearTimeout(dwellTimer)
      }

      if (rafId) {
        cancelAnimationFrame(rafId)
      }

      $petRoamDir.set(0)
      setRoamPose(null)
      setGlanceMirror(null)
    }
  }, [enabled, loopMs, petEdgePad, petH, petScreenRef, petW, readAreas, scope])

  return { roamPose, glanceMirror }
}
