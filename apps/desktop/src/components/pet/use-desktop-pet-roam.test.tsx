import { act, type MutableRefObject, type ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/store/pet', () => ({
  $petRoamDir: { set: vi.fn() }
}))

import { reactRoot } from '@/test/react-root'

import { petBoundsIn, type Rect } from './roam-desktop'
import { type DesktopPetRoamOptions, useDesktopPetRoam } from './use-desktop-pet-roam'

const mount = reactRoot()
// Re-render the mounted root (reactRoot().render always creates a fresh one).
const rerender = (ui: ReactNode) => act(() => void mount.root!.render(ui))

const PET_W = 64
const PET_H = 64
const PAD = 8
const LOCAL = (Math.max(80, PET_W + PAD * 2) - PET_W) / 2

const DESKTOP: Rect = { x: 0, y: 0, width: 1920, height: 1040 }
const HOST: Rect = { x: 300, y: 200, width: 800, height: 600 }

type Bounds = { x: number; y: number; width: number; height: number; petRect: { x: number; y: number } }

function installRaf() {
  const frames: FrameRequestCallback[] = []
  const cancel = vi.fn()

  Object.defineProperty(window, 'requestAnimationFrame', {
    configurable: true,
    value: vi.fn((cb: FrameRequestCallback) => frames.push(cb))
  })
  Object.defineProperty(window, 'cancelAnimationFrame', { configurable: true, value: cancel })

  return {
    cancel,
    pending: () => frames.length,
    // Run one frame 16ms later; returns whether a frame was waiting.
    step: async () => {
      const cb = frames.shift()

      await act(async () => {
        await vi.advanceTimersByTimeAsync(16)
        cb?.(performance.now())
      })

      return Boolean(cb)
    }
  }
}

function Harness(props: Partial<DesktopPetRoamOptions> & Pick<DesktopPetRoamOptions, 'readAreas' | 'petScreenRef'>) {
  useDesktopPetRoam({ enabled: true, loopMs: 1000, petEdgePad: PAD, petH: PET_H, petW: PET_W, scope: 'desktop', ...props })

  return null
}

describe('useDesktopPetRoam', () => {
  let setBounds: ReturnType<typeof vi.fn>
  let control: ReturnType<typeof vi.fn>
  let raf: ReturnType<typeof installRaf>
  const petScreenRef: MutableRefObject<{ x: number; y: number } | null> = { current: null }

  const setWindowOrigin = (x: number, y: number) => {
    Object.defineProperty(window, 'screenX', { configurable: true, value: x })
    Object.defineProperty(window, 'screenY', { configurable: true, value: y })
  }

  const boundsPushed = () => setBounds.mock.calls.map(c => c[0] as Bounds)
  // The pet sprite's screen position encoded in a pushed window rect.
  const petAt = (b: Bounds) => ({ x: b.x + b.petRect.x, y: b.y + b.petRect.y })

  // First beat: dwell timer (mean 4.2s, capped at 13s) then an async areas read.
  const fireBeat = () => act(async () => void (await vi.advanceTimersByTimeAsync(13_000)))

  const walkToEnd = async () => {
    for (let i = 0; i < 4000 && (await raf.step()); i++) {
      // keep stepping until the leg chain finishes
    }
  }

  beforeEach(() => {
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.useFakeTimers()
    raf = installRaf()
    setBounds = vi.fn()
    control = vi.fn()
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { petOverlay: { control, setBounds } }
    // Start resting on the desktop floor by default (972 - LOCAL); mid-air tests override this.
    setWindowOrigin(0, 1040 - PET_H - 4 - LOCAL)
    petScreenRef.current = null
    // 0.65: >= REST_CHANCE (0.62), >= HOP_CHANCE (0.2), >= CROSS_CHANCE (0.3),
    // and < STROLL_TOWARD_ROOM (0.85) -> a plain stroll toward the roomier side.
    vi.spyOn(Math, 'random').mockReturnValue(0.65)
    Object.defineProperty(window, 'matchMedia', {
      configurable: true,
      value: () => ({ addEventListener: () => undefined, matches: false, removeEventListener: () => undefined })
    })
  })

  afterEach(() => {
    mount.unmount()
    vi.useRealTimers()
    vi.restoreAllMocks()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('does nothing while disabled (hidden/minimized/resting/chat-open) — no timers, no frames', () => {
    const readAreas = vi.fn(async () => [DESKTOP])

    mount.render(<Harness enabled={false} petScreenRef={petScreenRef} readAreas={readAreas} />)

    expect(vi.getTimerCount()).toBe(0)
    expect(raf.pending()).toBe(0)
    expect(readAreas).not.toHaveBeenCalled()
  })

  it('respects reduced-motion: no autonomous movement at all', () => {
    Object.defineProperty(window, 'matchMedia', {
      configurable: true,
      value: () => ({ addEventListener: () => undefined, matches: true, removeEventListener: () => undefined })
    })

    mount.render(<Harness petScreenRef={petScreenRef} readAreas={async () => [DESKTOP]} />)

    expect(vi.getTimerCount()).toBe(0)
  })

  it('falls with gravity to the monitor floor when dropped in mid-air', async () => {
    const bounds = petBoundsIn(DESKTOP, PET_W, PET_H)

    setWindowOrigin(300 - LOCAL, 120 - LOCAL)
    mount.render(<Harness petScreenRef={petScreenRef} readAreas={async () => [DESKTOP]} />)

    // Settle timer (90ms) triggers the drop check without waiting for a full roam dwell.
    await act(async () => void (await vi.advanceTimersByTimeAsync(100)))
    await walkToEnd()

    const pushed = boundsPushed()

    expect(pushed.length).toBeGreaterThan(2)
    expect(petAt(pushed.at(-1)!)).toEqual({ x: 300, y: bounds.maxY })
    expect(control).toHaveBeenCalledWith(expect.objectContaining({ type: 'bounds' }))
  })

  it('drops with gravity while allowWander is false (chatbox open), reports frames via onPushBounds, and stays put after landing', async () => {
    const bounds = petBoundsIn(DESKTOP, PET_W, PET_H)
    const frames: Array<{ x: number; y: number }> = []
    const onDropSettled = vi.fn()
    const onPushBounds = vi.fn((pos: { x: number; y: number }) => {
      frames.push(pos)

      return true
    })

    petScreenRef.current = { x: 420, y: 150 }
    mount.render(
      <Harness
        allowWander={false}
        onDropSettled={onDropSettled}
        onPushBounds={onPushBounds}
        petScreenRef={petScreenRef}
        readAreas={async () => [DESKTOP]}
      />
    )

    await act(async () => void (await vi.advanceTimersByTimeAsync(100)))
    await walkToEnd()

    expect(frames.length).toBeGreaterThan(2)
    expect(frames.at(-1)).toEqual({ x: 420, y: bounds.maxY })
    expect(onDropSettled).toHaveBeenCalledTimes(1)
    // Custom onPushBounds handled layout (did not overwrite with tight pet-only window).
    expect(setBounds).not.toHaveBeenCalled()
    // No wander timer scheduled after landing while allowWander is false.
    expect(vi.getTimerCount()).toBe(0)
  })

  it('loafs on a timer, not RAF, until a beat decides to move (0% idle CPU while resting)', () => {
    mount.render(<Harness petScreenRef={petScreenRef} readAreas={async () => [DESKTOP]} />)

    expect(vi.getTimerCount()).toBe(1)
    expect(raf.pending()).toBe(0)
  })

  it('desktop scope: strolls across the desktop and stays inside the work area the whole way', async () => {
    const readAreas = vi.fn(async () => [DESKTOP])
    const bounds = petBoundsIn(DESKTOP, PET_W, PET_H)

    mount.render(<Harness petScreenRef={petScreenRef} readAreas={readAreas} />)
    await fireBeat()
    await walkToEnd()

    expect(readAreas).toHaveBeenCalledWith('desktop')

    const pushed = boundsPushed()

    expect(pushed.length).toBeGreaterThan(2)

    for (const b of pushed) {
      const p = petAt(b)

      expect(p.x).toBeGreaterThanOrEqual(bounds.minX)
      expect(p.x).toBeLessThanOrEqual(bounds.maxX)
      expect(p.y).toBeGreaterThanOrEqual(bounds.minY)
      expect(p.y).toBeLessThanOrEqual(bounds.maxY)
    }

    // It moved somewhere meaningful and persisted the resting spot.
    expect(Math.abs(petAt(pushed.at(-1)!).x - LOCAL)).toBeGreaterThan(50)
    expect(control).toHaveBeenCalledWith(expect.objectContaining({ type: 'bounds' }))
  })

  it('walks every pushed window rect at the tight pet-only size (the chatbox never inflates the drag/move window)', async () => {
    mount.render(<Harness petScreenRef={petScreenRef} readAreas={async () => [DESKTOP]} />)
    await fireBeat()
    await walkToEnd()

    for (const b of boundsPushed()) {
      expect(b.width).toBe(Math.max(80, PET_W + PAD * 2))
      expect(b.height).toBe(Math.max(80, PET_H + PAD * 2))
    }
  })

  it('manual drag pauses roaming immediately and releasing it resumes with a fresh rest beat', async () => {
    const readAreas = vi.fn(async () => [DESKTOP])
    const props = { petScreenRef, readAreas }

    mount.render(<Harness {...props} />)
    await fireBeat()
    await raf.step()
    await raf.step()

    const movedBefore = setBounds.mock.calls.length

    expect(movedBefore).toBeGreaterThan(0)

    // Pointer goes down on the pet -> the overlay flips `enabled` false.
    rerender(<Harness {...props} enabled={false} />)

    expect(raf.cancel).toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)

    // Even if a stale frame fires, a cancelled walk must not move the window.
    await raf.step()
    expect(setBounds.mock.calls.length).toBe(movedBefore)

    // Release -> enabled again -> roaming resumes on its own.
    rerender(<Harness {...props} enabled />)
    expect(vi.getTimerCount()).toBe(1)

    await fireBeat()
    await raf.step()
    await raf.step()
    expect(setBounds.mock.calls.length).toBeGreaterThan(movedBefore)
  })

  describe('window-only scope', () => {
    it('asks for the window scope and never leaves the Hermes window rect', async () => {
      const readAreas = vi.fn(async () => [HOST])
      const b = petBoundsIn(HOST, PET_W, PET_H)

      // Pet sits on the window floor.
      setWindowOrigin(HOST.x + 100 - LOCAL, HOST.y + HOST.height - PET_H - 4 - LOCAL)
      mount.render(<Harness petScreenRef={petScreenRef} readAreas={readAreas} scope="window" />)
      await fireBeat()
      await walkToEnd()

      expect(readAreas).toHaveBeenCalledWith('window')
      expect(boundsPushed().length).toBeGreaterThan(2)

      for (const pushed of boundsPushed()) {
        const p = petAt(pushed)

        expect(p.x).toBeGreaterThanOrEqual(b.minX)
        expect(p.x).toBeLessThanOrEqual(b.maxX)
        expect(p.y).toBeGreaterThanOrEqual(b.minY)
        expect(p.y).toBeLessThanOrEqual(b.maxY)
      }
    })

    it('stays put (no movement, keeps re-checking) while the window is minimized — no areas', async () => {
      const readAreas = vi.fn(async () => [] as Rect[])

      mount.render(<Harness petScreenRef={petScreenRef} readAreas={readAreas} scope="window" />)
      await fireBeat()

      expect(readAreas).toHaveBeenCalled()
      expect(setBounds).not.toHaveBeenCalled()
      expect(raf.pending()).toBe(0)
      // Next beat is already scheduled, so it resumes after the window is restored.
      expect(vi.getTimerCount()).toBe(1)
    })

    it('brings a pet that was dragged out of the Hermes window back inside, even on a "rest" roll', async () => {
      vi.spyOn(Math, 'random').mockReturnValue(0) // would normally rest
      const b = petBoundsIn(HOST, PET_W, PET_H)

      // Pet sits outside HOST, already at HOST's floor y so dropCheck doesn't fall first.
      setWindowOrigin(2400 - LOCAL, HOST.y + HOST.height - PET_H - 4 - LOCAL) // far outside HOST
      mount.render(<Harness petScreenRef={petScreenRef} readAreas={async () => [HOST]} scope="window" />)
      await fireBeat()
      await walkToEnd()

      const last = petAt(boundsPushed().at(-1)!)

      expect(last.x).toBe(b.maxX)
      expect(last.y).toBe(b.maxY)
    })

    it('follows the window after it is moved (areas are re-read every beat)', async () => {
      const moved: Rect = { x: 1000, y: 500, width: 700, height: 500 }
      let current = HOST
      const readAreas = vi.fn(async () => [current])

      setWindowOrigin(HOST.x + 100 - LOCAL, HOST.y + HOST.height - PET_H - 4 - LOCAL)
      mount.render(<Harness petScreenRef={petScreenRef} readAreas={readAreas} scope="window" />)
      // Let the initial dropCheck settle on HOST before moving the window.
      await act(async () => void (await vi.advanceTimersByTimeAsync(100)))

      current = moved
      await fireBeat()
      await walkToEnd()

      const p = petAt(boundsPushed().at(-1)!)
      const b = petBoundsIn(moved, PET_W, PET_H)

      expect(p.x).toBeGreaterThanOrEqual(b.minX)
      expect(p.x).toBeLessThanOrEqual(b.maxX)
      expect(p.y).toBeGreaterThanOrEqual(b.minY)
      expect(p.y).toBeLessThanOrEqual(b.maxY)
    })
  })

  it('switching scope restarts the loop with the new scope (modes never run together)', async () => {
    const readAreas = vi.fn(async () => [DESKTOP])
    const props = { petScreenRef, readAreas }

    mount.render(<Harness {...props} scope="desktop" />)
    await fireBeat()
    expect(readAreas).toHaveBeenLastCalledWith('desktop')

    rerender(<Harness {...props} scope="window" />)
    // Exactly one loop alive after the switch (the old timer/RAF were torn down).
    expect(vi.getTimerCount()).toBe(1)

    await fireBeat()
    expect(readAreas).toHaveBeenLastCalledWith('window')
  })

  it('cleans up timers and frames on unmount', async () => {
    mount.render(<Harness petScreenRef={petScreenRef} readAreas={async () => [DESKTOP]} />)
    await fireBeat()
    mount.unmount()

    expect(vi.getTimerCount()).toBe(0)
  })
})
