import { act, type RefObject, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/store/pet', () => ({
  $petMotion: { set: () => undefined },
  $petRoamDir: { set: () => undefined }
}))

import { reactRoot } from '@/test/react-root'

import { installWindowStateBridge, setDocumentHidden, type WindowStateBridge } from '../../test/window-state'

import { usePetRoam } from './use-pet-roam'

const mount = reactRoot()
let windowState: WindowStateBridge

function installRaf() {
  const request = vi.fn((_callback: FrameRequestCallback) => 1)
  const cancel = vi.fn()

  Object.defineProperty(window, 'requestAnimationFrame', { configurable: true, value: request })
  Object.defineProperty(window, 'cancelAnimationFrame', { configurable: true, value: cancel })

  return { cancel, request }
}

/** RAF frames the test runs itself, so the physics can advance one beat at a time. */
function installManualRaf() {
  const frames: FrameRequestCallback[] = []
  const request = vi.fn((callback: FrameRequestCallback) => {
    frames.push(callback)

    return frames.length
  })

  Object.defineProperty(window, 'requestAnimationFrame', { configurable: true, value: request })
  Object.defineProperty(window, 'cancelAnimationFrame', { configurable: true, value: vi.fn() })

  return {
    request,
    run: async (ms = 16) => {
      const callback = frames.shift()

      await act(async () => {
        await vi.advanceTimersByTimeAsync(ms)
        callback?.(performance.now())
      })
    }
  }
}

function RoamHarness({
  allowWander,
  isInteracting = () => false,
  onFrame
}: {
  allowWander?: () => boolean
  isInteracting?: () => boolean
  onFrame?: (point: { x: number; y: number }) => void
}) {
  const ref = useRef<HTMLDivElement | null>(null)

  usePetRoam({
    allowWander,
    commit: () => undefined,
    containerRef: ref as RefObject<HTMLDivElement | null>,
    enabled: true,
    isInteracting,
    loopMs: 1200,
    onFrame,
    overlayOpen: false,
    petH: 64,
    petW: 64,
    topInset: 0
  })

  return <div ref={ref} />
}

describe('usePetRoam RAF scheduling', () => {
  beforeEach(() => {
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.useFakeTimers()
    setDocumentHidden(false)
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    windowState = installWindowStateBridge()
    vi.spyOn(Math, 'random').mockReturnValue(0)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 164,
      height: 64,
      left: 100,
      right: 164,
      top: 100,
      width: 64,
      x: 100,
      y: 100,
      toJSON: () => ({})
    } as DOMRect)
  })

  afterEach(() => {
    mount.unmount()
    vi.useRealTimers()
    vi.restoreAllMocks()
    setDocumentHidden(false)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('uses a pause timer, not RAF, while dwelling at idle', () => {
    const raf = installRaf()

    mount.render(<RoamHarness />)

    expect(raf.request).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(1)
  })

  it('clears the pause wakeup while the Electron window is paused and restarts it when visible', () => {
    const raf = installRaf()

    mount.render(<RoamHarness />)
    expect(vi.getTimerCount()).toBe(1)

    windowState.emit({ isMinimized: true, isVisible: false })

    expect(raf.cancel).not.toHaveBeenCalled()
    expect(raf.request).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)

    windowState.emit({ isMinimized: false, isVisible: true })

    expect(raf.request).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(1)
  })

  it('re-seeds and clamps the wander into a viewport that shrank under app zoom', () => {
    installRaf()
    mount.render(<RoamHarness />)

    const el = mount.container!.firstElementChild as HTMLElement

    // app zoom-in shrinks the layout viewport but the loop's `cur` still holds
    // the pre-zoom coordinates; the resize must re-seed from the live clamp.
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 120 })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 120 })
    void act(() => {
      window.dispatchEvent(new Event('resize'))
    })

    expect(el.style.left).toBe('56px')
    // The sprite's transparent foot padding may rest 4px past the bottom edge
    // so the visible feet meet the floor (#167865 review).
    expect(el.style.top).toBe('60px')
  })

  it('walks the window floor instead of falling forever when the status bar is hidden', async () => {
    const frames = installManualRaf()

    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 600 })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 240 })
    vi.spyOn(Math, 'random').mockReturnValue(0.9)

    mount.render(<RoamHarness />)
    const el = mount.container!.firstElementChild as HTMLElement

    // The seeded rect (top 100) is in the air: the first beat drops it to the
    // floor rest line, which hangs 4px past the bottom edge (transparent feet).
    await act(() => vi.advanceTimersByTimeAsync(2000))
    for (let i = 0; i < 40; i += 1) {
      await frames.run()
    }
    expect(el.style.top).toBe('180px')

    // On the floor the next beat must choose a walk, not another fall: the
    // clamp has to keep the resting overhang or every later plan sees air.
    await act(() => vi.advanceTimersByTimeAsync(10_000))
    const from = el.style.left
    for (let i = 0; i < 10; i += 1) {
      await frames.run()
    }
    expect(el.style.top).toBe('180px')
    expect(el.style.left).not.toBe(from)
  })

  it('still drops with gravity and emits onFrame when allowWander is false (chatbox open), then rests without strolling', async () => {
    const frames = installManualRaf()
    const seen: Array<{ x: number; y: number }> = []

    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 600 })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 240 })
    vi.spyOn(Math, 'random').mockReturnValue(0.9)

    mount.render(<RoamHarness allowWander={() => false} onFrame={pt => seen.push(pt)} />)
    const el = mount.container!.firstElementChild as HTMLElement

    await act(() => vi.advanceTimersByTimeAsync(2000))
    for (let i = 0; i < 40; i += 1) {
      await frames.run()
    }
    expect(el.style.top).toBe('180px')
    expect(seen.length).toBeGreaterThan(2)

    // Once grounded, it must NOT wander away while allowWander is false.
    const landedX = el.style.left
    await act(() => vi.advanceTimersByTimeAsync(15_000))
    for (let i = 0; i < 10; i += 1) {
      await frames.run()
    }
    expect(el.style.left).toBe(landedX)
  })

  it('keeps idle movement scheduled while unfocused and cleans up on unmount', () => {
    const raf = installRaf()

    mount.render(<RoamHarness />)
    expect(vi.getTimerCount()).toBe(1)

    act(() => window.dispatchEvent(new Event('blur')))
    expect(vi.getTimerCount()).toBe(1)

    act(() => window.dispatchEvent(new Event('focus')))
    expect(vi.getTimerCount()).toBe(1)

    mount.unmount()
    expect(vi.getTimerCount()).toBe(0)

    act(() => {
      vi.advanceTimersByTime(2000)
      window.dispatchEvent(new Event('focus'))
    })
    expect(raf.request).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })
})
