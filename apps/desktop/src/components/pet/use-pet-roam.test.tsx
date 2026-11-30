import { act, type RefObject, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const roamSignals = vi.hoisted(() => ({ dir: 0 as number, motion: null as null | string }))

vi.mock('@/store/pet', () => ({
  $petMotion: { set: (pose: null | string) => void (roamSignals.motion = pose) },
  $petRoamDir: { set: (dir: number) => void (roamSignals.dir = dir) }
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

function RoamHarness({ isInteracting = () => false }: { isInteracting?: () => boolean }) {
  const ref = useRef<HTMLDivElement | null>(null)

  usePetRoam({
    commit: () => undefined,
    containerRef: ref as RefObject<HTMLDivElement | null>,
    enabled: true,
    isInteracting,
    loopMs: 1200,
    overlayOpen: false,
    petH: 64,
    petW: 64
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

describe('usePetRoam walk signals', () => {
  let frames: FrameRequestCallback[] = []

  // Stand on the jsdom floor (1024×768 window, 64 px pet → rest top 708) so the first beat walks, not falls.
  const standingRect = { bottom: 772, height: 64, left: 100, right: 164, top: 708, width: 64, x: 100, y: 708 }

  const runFrame = () => {
    const pending = frames
    frames = []
    act(() => {
      vi.advanceTimersByTime(16)
      pending.forEach(callback => callback(performance.now()))
    })
  }

  beforeEach(() => {
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'performance', 'Date'] })
    setDocumentHidden(false)
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    windowState = installWindowStateBridge()
    // 0.7: past REST_CHANCE (so the beat moves) and toward the roomier right side.
    vi.spyOn(Math, 'random').mockReturnValue(0.7)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      ...standingRect,
      toJSON: () => ({})
    } as DOMRect)
    frames = []
    Object.defineProperty(window, 'requestAnimationFrame', {
      configurable: true,
      value: (callback: FrameRequestCallback) => frames.push(callback)
    })
    Object.defineProperty(window, 'cancelAnimationFrame', { configurable: true, value: () => undefined })
  })

  afterEach(() => {
    mount.unmount()
    vi.useRealTimers()
    vi.restoreAllMocks()
    setDocumentHidden(false)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('never moves the pet on a rest pose after the window was hidden mid-walk', () => {
    let pet: HTMLDivElement | null = null

    function Harness() {
      const ref = useRef<HTMLDivElement | null>(null)
      usePetRoam({
        commit: () => undefined,
        containerRef: ref as RefObject<HTMLDivElement | null>,
        enabled: true,
        isInteracting: () => false,
        loopMs: 1200,
        overlayOpen: false,
        petH: 64,
        petW: 64
      })

      return <div ref={el => void (ref.current = pet = el)} />
    }

    mount.render(<Harness />)
    act(() => vi.advanceTimersByTime(1300))
    runFrame()
    expect(roamSignals).toEqual({ dir: 1, motion: 'run' })
    runFrame()

    windowState.emit({ isMinimized: true, isVisible: false })
    expect(roamSignals).toEqual({ dir: 0, motion: null })
    windowState.emit({ isMinimized: false, isVisible: true })

    // Whatever the loop does on resume, the pet may only travel while it shows the walk.
    for (let i = 0; i < 40; i += 1) {
      const before = pet!.style.left
      runFrame()

      if (pet!.style.left !== before) {
        expect(roamSignals.motion).toBe('run')
        expect(roamSignals.dir).not.toBe(0)
      }
    }
  })
})
