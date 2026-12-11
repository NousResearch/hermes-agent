import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $promptPinned } from '@/store/prompt-pin'
import { $shellChoice } from '@/store/shell-variant'

import { useStickyPromptClip } from './use-sticky-prompt-clip'

const rect = (top: number, height: number) => ({ top, bottom: top + height, height }) as DOMRect

afterEach(() => {
  cleanup()
  $promptPinned.set(true)
  $shellChoice.set(null)
  window.document.documentElement.style.removeProperty('--browser-ui-scale')
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('clips only visible covered siblings, follows resize, and releases styles and observers on hide', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 500))

  const makeGroup = () => {
    const group = window.document.createElement('div')
    group.dataset.slot = 'aui_message-group'
    const editor = window.document.createElement('div')
    editor.style.display = 'contents'
    const prompt = window.document.createElement('div')
    prompt.dataset.slot = 'aui_user-message-root'
    prompt.style.top = '5px'
    const attachments = window.document.createElement('div')
    const reply = window.document.createElement('div')
    group.append(editor, reply)
    editor.append(prompt, attachments)
    content.append(group)

    return {
      group,
      prompt,
      attachments,
      reply,
      promptRect: vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(5, 60)),
      attachmentRect: vi.spyOn(attachments, 'getBoundingClientRect').mockReturnValue(rect(-50, 40)),
      replyRect: vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(-10, 900))
    }
  }

  const visible = makeGroup()
  const skipped = makeGroup()
  vi.spyOn(visible.group, 'getBoundingClientRect').mockReturnValue(rect(0, 900))
  vi.spyOn(skipped.group, 'getBoundingClientRect').mockReturnValue(rect(900, 900))
  let intersection: IntersectionObserverCallback
  let resize: ResizeObserverCallback
  let frame: FrameRequestCallback | undefined
  const disconnect = vi.fn()
  const observe = vi.fn()
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(callback: IntersectionObserverCallback) {
        intersection = callback
      }
      observe = observe
      disconnect = disconnect
    }
  )
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: ResizeObserverCallback) {
        resize = callback
      }
      observe() {}
      unobserve() {}
      disconnect = disconnect
    }
  )
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const flush = () =>
    act(() => {
      const run = frame
      frame = undefined
      run?.(0)
    })

  const options = {
    scrollRef: { current: viewport },
    contentRef: { current: content },
    paneVisible: true,
    rows: 'initial'
  }

  const { rerender } = renderHook(props => useStickyPromptClip(props), { initialProps: options })
  expect(observe).toHaveBeenCalledWith(skipped.group)
  act(() =>
    intersection(
      [
        {
          target: visible.group,
          isIntersecting: true,
          intersectionRatio: 1,
          boundingClientRect: rect(0, 900),
          intersectionRect: rect(0, 500),
          rootBounds: rect(0, 500),
          time: 0
        }
      ],
      {} as IntersectionObserver
    )
  )
  flush()
  expect(visible.reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('75')
  expect(visible.attachments.style.getPropertyValue('--sticky-prompt-clip')).toBe('40')
  expect(visible.prompt.hasAttribute('data-sticky-prompt-clip')).toBe(false)
  expect(skipped.promptRect).not.toHaveBeenCalled()
  expect(skipped.replyRect).not.toHaveBeenCalled()

  // A new message or backfill changes rows while the same prompt is pinned.
  // Its existing mask must survive the commit, before any observer/rAF delivery.
  rerender({ ...options, rows: 'appended' })
  expect(visible.reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('75')
  expect(disconnect).not.toHaveBeenCalled()

  visible.promptRect.mockReturnValue(rect(5, 120))
  act(() => resize([], {} as ResizeObserver))
  flush()
  expect(visible.reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('135')

  visible.promptRect.mockReturnValue(rect(80, 120))
  act(() => viewport.dispatchEvent(new Event('scroll')))
  flush()
  expect(visible.reply.hasAttribute('data-sticky-prompt-clip')).toBe(false)
  expect(visible.attachments.hasAttribute('data-sticky-prompt-clip')).toBe(false)

  visible.promptRect.mockReturnValue(rect(5, 120))
  act(() => viewport.dispatchEvent(new Event('scroll')))
  flush()
  expect(visible.reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
  rerender({ ...options, paneVisible: false })
  expect(visible.reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('')
  expect(disconnect).toHaveBeenCalledTimes(2)
})

it('publishes the edge of a prompt at rest, and withdraws it while the prompt is pushed out', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(100, 500))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '48px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)
  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(0, 900))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(148, 44))
  const replyRect = vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(60, 900))

  let frame: FrameRequestCallback | undefined
  let scrolled: (() => void) | undefined
  vi.spyOn(viewport, 'addEventListener').mockImplementation((type, listener) => {
    if (type === 'scroll') {
      scrolled = listener as () => void
    }
  })

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const scroll = () =>
    act(() => {
      scrolled?.()
      const run = frame
      frame = undefined
      run?.(0)
    })

  const { unmount } = renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      edgeRef: { current: edge },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  // Pinned 48px below the viewport's top, 44px tall, with the reply running under it: it ends at 92,
  // and the edge is published a whole px above that.
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('91')

  // The next turn pushes it up: no still edge to soften, and the last position is kept to fade from.
  promptRect.mockReturnValue(rect(120, 44))
  scroll()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('91')

  // Back at rest, but its reply starts below it: nothing is covered, so nothing to soften.
  promptRect.mockReturnValue(rect(148, 44))
  replyRect.mockReturnValue(rect(210, 900))
  scroll()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)

  replyRect.mockReturnValue(rect(60, 900))
  scroll()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)

  unmount()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('')
})

it('publishes the edge a whole px above the clip line when the prompt ends between pixels', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  viewport.append(content)
  const viewportRect = vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 600))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '48px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)
  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(0, 2000))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(48, 44))
  vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(-100, 2000))

  let frame: FrameRequestCallback | undefined
  let scrolled: (() => void) | undefined
  vi.spyOn(viewport, 'addEventListener').mockImplementation((type, listener) => {
    if (type === 'scroll') {
      scrolled = listener as () => void
    }
  })

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const scroll = () =>
    act(() => {
      scrolled?.()
      const run = frame
      frame = undefined
      run?.(0)
    })

  renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      edgeRef: { current: edge },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  // The reply is clipped at the prompt's exact end, while the strip's paint snaps to device pixels. A
  // strip rounded onto or past the clip line leaves the row of the reply under it uncovered (Windows
  // display scaling, Webapp UI scale); one whole px above the line, it covers that row at any scale.
  for (const scale of [1, 1.25, 1.5]) {
    window.document.documentElement.style.setProperty('--browser-ui-scale', String(scale))
    viewportRect.mockReturnValue(rect(0, 600 * scale))

    for (const clipLine of [92, 92.25, 92.5, 92.6, 92.99]) {
      promptRect.mockReturnValue(rect(48 * scale, (clipLine - 48) * scale))
      scroll()
      const published = Number(edge.style.getPropertyValue('--sticky-prompt-edge'))

      expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)
      expect(Number.isInteger(published)).toBe(true)
      expect(clipLine - published).toBeGreaterThanOrEqual(1)
      expect(clipLine - published).toBeLessThan(2)
    }
  }
})

it('stands down while prompts are unpinned and drops the clips and edge it wrote', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(100, 500))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '48px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)
  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(0, 900))
  vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(148, 44))
  vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(60, 900))

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => {})

  $shellChoice.set(true)
  renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      edgeRef: { current: edge },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)

  act(() => {
    $promptPinned.set(false)
  })

  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(false)
  expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('')
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)

  act(() => {
    $promptPinned.set(true)
  })

  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)
})

it('writes unitless CSS-px numbers under browser UI scale and re-measures when UI scale changes', () => {
  window.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')

  let onZoomChanged: (() => void) | undefined
  const unsubscribe = vi.fn()
  Object.assign(window, {
    hermesDesktop: {
      zoom: {
        onChanged: (callback: () => void) => {
          onZoomChanged = callback

          return unsubscribe
        }
      }
    }
  })

  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 750))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '10px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)
  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(0, 3000))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(15, 90))
  const replyRect = vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(-1395, 3000))

  let frame: FrameRequestCallback | undefined

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const { unmount } = renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      edgeRef: { current: edge },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('1000')
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('69')

  window.document.documentElement.style.setProperty('--browser-ui-scale', '1')
  promptRect.mockReturnValue(rect(10, 60))
  replyRect.mockReturnValue(rect(-430, 2000))
  act(() => {
    onZoomChanged?.()
    const run = frame
    frame = undefined
    run?.(0)
  })

  expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('500')
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('69')

  unmount()
  expect(unsubscribe).toHaveBeenCalledTimes(1)
})

it('clips earlier turns above the sticky prompt without activating the edge fade until content straddles it', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(100, 600))

  const turn1 = window.document.createElement('div')
  turn1.dataset.slot = 'aui_message-group'
  const turn1Body = window.document.createElement('div')
  turn1.append(turn1Body)

  const turn2 = window.document.createElement('div')
  turn2.dataset.slot = 'aui_message-group'
  const prompt2 = window.document.createElement('div')
  prompt2.dataset.slot = 'aui_user-message-root'
  prompt2.style.top = '48px'
  const reply2 = window.document.createElement('div')
  turn2.append(prompt2, reply2)

  content.append(turn1, turn2)
  vi.spyOn(turn1, 'getBoundingClientRect').mockReturnValue(rect(-160, 300))
  vi.spyOn(turn1Body, 'getBoundingClientRect').mockReturnValue(rect(-160, 352))
  vi.spyOn(turn2, 'getBoundingClientRect').mockReturnValue(rect(148, 500))
  vi.spyOn(prompt2, 'getBoundingClientRect').mockReturnValue(rect(148, 44))
  const reply2Rect = vi.spyOn(reply2, 'getBoundingClientRect').mockReturnValue(rect(210, 120))

  let frame: FrameRequestCallback | undefined
  let scrolled: (() => void) | undefined
  vi.spyOn(viewport, 'addEventListener').mockImplementation((type, listener) => {
    if (type === 'scroll') {
      scrolled = listener as () => void
    }
  })

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const scroll = () =>
    act(() => {
      scrolled?.()
      const run = frame
      frame = undefined
      run?.(0)
    })

  renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      edgeRef: { current: edge },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  // Turn 1 ends at y=192 (flush with exclusionBottom=192): still fully clipped behind the
  // translucent sticky prompt, but nothing straddles the lower edge so the fade curtain stays off.
  expect(turn1Body.hasAttribute('data-sticky-prompt-clip')).toBe(true)
  expect(turn1Body.style.getPropertyValue('--sticky-prompt-clip')).toBe('352')
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)

  // A sub-pixel graze at exclusionBottom must not flicker the edge curtain on.
  reply2Rect.mockReturnValue(rect(191.75, 160))
  scroll()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)

  // Once turn 2's reply genuinely scrolls across exclusionBottom, the edge activates.
  reply2Rect.mockReturnValue(rect(160, 200))
  scroll()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('91')
})

it('suppresses the edge fade when the unobscured transcript space above the docked composer is tight', () => {
  const surface = window.document.createElement('div')
  surface.setAttribute('data-chat-surface', '')
  surface.style.setProperty('--composer-measured-height', '240px')
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  viewport.append(content)
  surface.append(viewport, edge)
  window.document.body.append(surface)

  const surfaceRect = vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue(rect(0, 560))
  const viewportRect = vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(48, 460))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '0px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)

  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(0, 600))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(48, 152))
  const replyRect = vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(120, 400))

  let frame: FrameRequestCallback | undefined
  let scrolled: (() => void) | undefined
  vi.spyOn(viewport, 'addEventListener').mockImplementation((type, listener) => {
    if (type === 'scroll') {
      scrolled = listener as () => void
    }
  })

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frame = callback

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {
    frame = undefined
  })

  const scroll = () =>
    act(() => {
      scrolled?.()
      const run = frame
      frame = undefined
      run?.(0)
    })

  try {
    renderHook(() =>
      useStickyPromptClip({
        contentRef: { current: content },
        edgeRef: { current: edge },
        paneVisible: true,
        rows: 'rows',
        scrollRef: { current: viewport }
      })
    )

    // Dock top = 560 - 240 = 320; exclusionBottom = 200 -> only 120 CSS px unobscured.
    // Reply stays clipped, while the fade curtain is suppressed so live content remains legible.
    expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
    expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('80')
    expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)

    // Once the composer shrinks or viewport grows enough (dock top = 560 - 120 = 440 -> 240px free),
    // the edge fade activates normally.
    surface.style.setProperty('--composer-measured-height', '120px')
    scroll()
    expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)
    expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('151')

    // Under 1.5x browser UI scale, 180 rendered px between edge and dock is only 120 CSS px -> suppressed.
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')
    surface.style.setProperty('--composer-measured-height', '240px')
    surfaceRect.mockReturnValue(rect(0, 840))
    viewportRect.mockReturnValue(rect(72, 690))
    promptRect.mockReturnValue(rect(72, 228))
    replyRect.mockReturnValue(rect(180, 600))
    scroll()
    expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('80')
    expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)
  } finally {
    surface.remove()
  }
})
