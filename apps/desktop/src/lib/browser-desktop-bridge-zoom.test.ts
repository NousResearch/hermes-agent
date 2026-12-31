// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { pageStorage } from '@/test/page-storage'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import {
  browserUiScale,
  createBrowserZoom,
  layoutRect,
  layoutViewport,
  onBrowserZoomSettled,
  toLayoutRect
} from './browser-zoom'

const win = window

beforeEach(() => {
  seedWebappSession('served-token')
  localStorage.clear()
  vi.stubGlobal('devicePixelRatio', 1.5)
})

afterEach(() => {
  Reflect.deleteProperty(win, 'hermesDesktop')
  clearWebappSession()
  document.documentElement.style.removeProperty('zoom')
  document.documentElement.style.removeProperty('--browser-ui-scale')
  delete document.documentElement.dataset.hermesDesktopHost
  localStorage.clear()
  vi.unstubAllGlobals()
})

describe('browser UI scale', () => {
  it('reports app scale independently of display density and applies preset changes before notifying', async () => {
    expect(installBrowserDesktopBridge()).toBe(true)
    const zoom = win.hermesDesktop!.zoom!
    expect((await zoom.get()).percent).toBe(100)

    const onChanged = vi.fn(({ percent }: { percent: number }) => {
      expect(Number(document.documentElement.style.zoom)).toBe(percent / 100)
    })

    const stop = zoom.onChanged(onChanged)
    zoom.setPercent(150)

    expect((await zoom.get()).percent).toBe(150)
    expect(document.documentElement.style.zoom).toBe('1.5')
    expect(document.documentElement.style.getPropertyValue('--browser-ui-scale')).toBe('1.5')
    expect(onChanged).toHaveBeenCalledWith(expect.objectContaining({ percent: 150 }))
    stop()
    zoom.setPercent(125)
    expect(onChanged).toHaveBeenCalledTimes(1)
  })

  it('restores app scale on reload without sharing it across hosted base paths', async () => {
    createBrowserZoom('/first').setPercent(150)
    const restored = createBrowserZoom('/first')
    expect((await restored.get()).percent).toBe(150)
    expect(document.documentElement.style.zoom).toBe('1.5')
    expect(restored.factor!()).toBe(1.5)
    expect((await createBrowserZoom('/second').get()).percent).toBe(100)
  })

  it('keeps scaling usable when storage is blocked and rejects invalid scale inputs', async () => {
    const read = vi.spyOn(pageStorage(), 'getItem').mockImplementation(() => {
      throw new Error('storage denied')
    })

    const write = vi.spyOn(pageStorage(), 'setItem').mockImplementation(() => {
      throw new Error('storage denied')
    })

    const zoom = createBrowserZoom('')
    const resized = vi.fn()
    window.addEventListener('resize', resized)
    zoom.setPercent(175)
    expect(read).toHaveBeenCalled()
    expect(write).toHaveBeenCalled()
    expect(document.documentElement.style.zoom).toBe('1.75')
    expect((await zoom.get()).percent).toBe(175)
    expect(resized).toHaveBeenCalledTimes(1)
    window.removeEventListener('resize', resized)
    zoom.setPercent(Number.NaN)
    expect((await zoom.get()).percent).toBe(100)
    zoom.setPercent(-10)
    expect((await zoom.get()).percent).toBe(100)
    vi.restoreAllMocks()
  })

  it('prefers element.currentCSSZoom over --browser-ui-scale and falls back when absent', () => {
    document.documentElement.style.setProperty('--browser-ui-scale', '1.5')
    const element = document.createElement('div')
    expect(browserUiScale(element)).toBe(1.5)

    Object.defineProperty(element, 'currentCSSZoom', { configurable: true, value: 1 })
    expect(browserUiScale(element)).toBe(1)

    Object.defineProperty(element, 'currentCSSZoom', { configurable: true, value: 1.25 })
    expect(browserUiScale(element)).toBe(1.25)
  })

  it('without currentCSSZoom, converts by the zoom the element was measured at, not the stored scale', () => {
    // WebKit has no currentCSSZoom, and in the task that set a new scale it can still measure a box
    // at the previous one: here the stored scale says 1.25 while the box is still unzoomed.
    document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    const element = document.createElement('div')
    Object.defineProperty(element, 'offsetWidth', { configurable: true, value: 800 })
    Object.defineProperty(element, 'offsetHeight', { configurable: true, value: 186 })
    const measure = vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 800, 186))
    expect(browserUiScale(element)).toBe(1)

    measure.mockReturnValue(new DOMRect(0, 0, 1000, 232.5))
    expect(browserUiScale(element)).toBe(1.25)
  })

  it('converts rects and viewport dimensions into layout CSS pixels and settles zoom changes over two frames', () => {
    document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    const element = document.createElement('div')
    Object.defineProperty(element, 'currentCSSZoom', { configurable: true, value: 1.25 })
    vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(new DOMRect(500, 250, 125, 25))

    expect(toLayoutRect(new DOMRect(500, 250, 125, 25), 1.25)).toEqual({
      bottom: 220,
      height: 20,
      left: 400,
      right: 500,
      top: 200,
      width: 100
    })
    expect(layoutRect(element)).toEqual({
      bottom: 220,
      height: 20,
      left: 400,
      right: 500,
      top: 200,
      width: 100
    })
    expect(layoutViewport({ height: 800, width: 1200 }, element)).toEqual({ height: 640, width: 960 })

    // Live zoom change runs synchronously plus two RAF settle passes, and cleanup cancels pending frames.
    const rafQueue: FrameRequestCallback[] = []
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      rafQueue.push(cb)

      return rafQueue.length
    })
    const cancelSpy = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {})

    try {
      expect(installBrowserDesktopBridge()).toBe(true)
      const hits = vi.fn()
      const stop = onBrowserZoomSettled(hits)

      win.hermesDesktop!.zoom!.setPercent(150)
      expect(hits).toHaveBeenCalledTimes(1)
      expect(rafQueue).toHaveLength(1)

      rafQueue.shift()!(16)
      expect(hits).toHaveBeenCalledTimes(2)
      expect(rafQueue).toHaveLength(1)

      rafQueue.shift()!(32)
      expect(hits).toHaveBeenCalledTimes(3)
      expect(rafQueue).toHaveLength(0)

      // Unsubscribing while a settle frame is queued cancels it and stops future notifications.
      win.hermesDesktop!.zoom!.setPercent(125)
      expect(hits).toHaveBeenCalledTimes(4)
      stop()
      expect(cancelSpy).toHaveBeenCalled()
      win.hermesDesktop!.zoom!.setPercent(100)
      expect(hits).toHaveBeenCalledTimes(4)
    } finally {
      rafSpy.mockRestore()
      cancelSpy.mockRestore()
    }
  })
})
