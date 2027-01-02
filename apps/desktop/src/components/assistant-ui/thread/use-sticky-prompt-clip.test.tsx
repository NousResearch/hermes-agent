import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { beginSashDrag, endSashDrag } from '@/components/pane-shell/geometry'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { $promptPinned } from '@/store/prompt-pin'
import { $shellChoice } from '@/store/shell-variant'

import { useStickyPromptClip } from './use-sticky-prompt-clip'

const rect = (top: number, height: number, left = 0) => ({ bottom: top + height, height, left, top }) as DOMRect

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

it('reuses measured group rectangles to skip distant prompt reads', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 500))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)

  const groupRect = vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(200, 500))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(200, 40))
  vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(240, 400))

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => {})

  renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  expect(groupRect).toHaveBeenCalled()
  expect(promptRect).not.toHaveBeenCalled()
})

it('refreshes cached geometry for visible groups on scroll with another observer target pending', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 500))

  const visibleGroup = window.document.createElement('div')
  visibleGroup.dataset.slot = 'aui_message-group'
  const visiblePrompt = window.document.createElement('div')
  visiblePrompt.dataset.slot = 'aui_user-message-root'
  visiblePrompt.style.top = '0px'
  const visibleReply = window.document.createElement('div')
  visibleGroup.append(visiblePrompt, visibleReply)

  const distantGroup = window.document.createElement('div')
  distantGroup.dataset.slot = 'aui_message-group'
  const distantPrompt = window.document.createElement('div')
  distantPrompt.dataset.slot = 'aui_user-message-root'
  distantGroup.append(distantPrompt)

  const observerTarget = window.document.createElement('div')
  observerTarget.dataset.slot = 'aui_message-group'
  content.append(visibleGroup, observerTarget, distantGroup)

  const visibleGroupRect = vi.spyOn(visibleGroup, 'getBoundingClientRect').mockReturnValue(rect(200, 500))
  const visiblePromptRect = vi.spyOn(visiblePrompt, 'getBoundingClientRect').mockReturnValue(rect(200, 40))
  vi.spyOn(visibleReply, 'getBoundingClientRect').mockReturnValue(rect(190, 100))
  const observerTargetRect = vi.spyOn(observerTarget, 'getBoundingClientRect').mockReturnValue(rect(300, 500))
  const distantGroupRect = vi.spyOn(distantGroup, 'getBoundingClientRect').mockReturnValue(rect(1000, 500))

  let queued: IntersectionObserverEntry[] = []
  let frame: FrameRequestCallback | undefined
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
      takeRecords() {
        return queued.splice(0)
      }
    }
  )
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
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

  renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  expect(distantGroupRect).toHaveBeenCalledTimes(1)
  visibleGroupRect.mockReturnValue(rect(0, 500))
  visiblePromptRect.mockReturnValue(rect(0, 40))
  vi.spyOn(visibleReply, 'getBoundingClientRect').mockReturnValue(rect(-10, 100))
  queued = [
    {
      target: observerTarget,
      isIntersecting: true,
      intersectionRatio: 1,
      boundingClientRect: rect(300, 500),
      intersectionRect: rect(300, 200),
      rootBounds: rect(0, 500),
      time: 0
    } as IntersectionObserverEntry
  ]

  void act(() => viewport.dispatchEvent(new Event('scroll')))
  flush()

  expect(visibleGroupRect).toHaveBeenCalledTimes(2)
  expect(observerTargetRect).toHaveBeenCalledTimes(2)
  expect(distantGroupRect).toHaveBeenCalledTimes(1)
  expect(visibleReply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
})

it('keeps current geometry after a deferred reconcile drains a stale observer record', () => {
  const surface = window.document.createElement('div')
  surface.setAttribute('data-chat-surface', '')
  surface.setAttribute('data-session-switching', 'true')
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  surface.append(viewport)
  window.document.body.append(surface)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 500))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '0px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)

  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(0, 500))
  vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(0, 40))
  vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(-10, 100))

  let queued: IntersectionObserverEntry[] = [
    {
      target: group,
      isIntersecting: true,
      intersectionRatio: 1,
      boundingClientRect: rect(1000, 500),
      intersectionRect: rect(1000, 0),
      rootBounds: rect(0, 500),
      time: 0
    } as IntersectionObserverEntry
  ]
  let frame: FrameRequestCallback | undefined
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
      takeRecords() {
        return queued.splice(0)
      }
    }
  )
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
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

  try {
    renderHook(() =>
      useStickyPromptClip({
        contentRef: { current: content },
        paneVisible: true,
        rows: 'rows',
        scrollRef: { current: viewport }
      })
    )

    flush()
    expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)

    void act(() => viewport.dispatchEvent(new Event('scroll')))
    flush()
    expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
  } finally {
    surface.remove()
  }
})

it('reactivates a group from live geometry when a stale observer callback says it is hidden', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 500))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '0px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)

  const groupRect = vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(1_000, 500))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(1_000, 40))
  const replyRect = vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(990, 100))

  let intersection: IntersectionObserverCallback
  let frame: FrameRequestCallback | undefined
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(callback: IntersectionObserverCallback) {
        intersection = callback
      }
      observe() {}
      unobserve() {}
      disconnect() {}
      takeRecords() {
        return []
      }
    }
  )
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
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

  renderHook(() => useStickyPromptClip(options))
  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(false)

  groupRect.mockReturnValue(rect(0, 500))
  promptRect.mockReturnValue(rect(0, 40))
  replyRect.mockReturnValue(rect(-10, 100))

  act(() =>
    intersection(
      [
        {
          target: group,
          isIntersecting: false,
          intersectionRatio: 0,
          boundingClientRect: rect(1_000, 500),
          intersectionRect: rect(0, 0),
          rootBounds: rect(0, 500),
          time: 0
        }
      ],
      {} as IntersectionObserver
    )
  )
  flush()

  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)

  act(() =>
    intersection(
      [
        {
          target: group,
          isIntersecting: false,
          intersectionRatio: 0,
          boundingClientRect: rect(1_000, 500),
          intersectionRect: rect(0, 0),
          rootBounds: rect(0, 500),
          time: 1
        }
      ],
      {} as IntersectionObserver
    )
  )
  flush()

  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
})

it('refreshes group rectangles on scroll before activating a group that moved into range', () => {
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  viewport.append(content)
  vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(0, 500))

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '0px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)

  const groupRect = vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(1000, 500))
  const promptRect = vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(1000, 40))
  const replyRect = vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(990, 100))

  let queued: IntersectionObserverEntry[] = []
  let frame: FrameRequestCallback | undefined
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
      takeRecords() {
        return queued.splice(0)
      }
    }
  )
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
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

  renderHook(() =>
    useStickyPromptClip({
      contentRef: { current: content },
      paneVisible: true,
      rows: 'rows',
      scrollRef: { current: viewport }
    })
  )

  groupRect.mockReturnValue(rect(0, 500))
  promptRect.mockReturnValue(rect(0, 40))
  replyRect.mockReturnValue(rect(-10, 100))
  queued = [
    {
      target: group,
      isIntersecting: true,
      intersectionRatio: 1,
      boundingClientRect: rect(0, 500),
      intersectionRect: rect(0, 500),
      rootBounds: rect(0, 500),
      time: 0
    } as IntersectionObserverEntry
  ]

  void act(() => viewport.dispatchEvent(new Event('scroll')))
  flush()

  expect(groupRect).toHaveBeenCalledTimes(2)
  expect(promptRect).toHaveBeenCalled()
  expect(reply.hasAttribute('data-sticky-prompt-clip')).toBe(true)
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

  // Pinned 48px below the viewport's top, 44px tall, with the reply running under it.
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(true)
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('92')

  // The next turn pushes it up: no still edge to soften, and the last position is kept to fade from.
  promptRect.mockReturnValue(rect(120, 44))
  scroll()
  expect(edge.hasAttribute('data-sticky-prompt-edge')).toBe(false)
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('92')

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

  const frames = new Map<number, FrameRequestCallback>()
  let nextFrameId = 1

  const Observer = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('IntersectionObserver', Observer)
  vi.stubGlobal('ResizeObserver', Observer)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    const id = nextFrameId++
    frames.set(id, callback)

    return id
  })
  vi.stubGlobal('cancelAnimationFrame', (id: number) => {
    frames.delete(id)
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
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('70')

  window.document.documentElement.style.setProperty('--browser-ui-scale', '1')
  promptRect.mockReturnValue(rect(10, 60))
  replyRect.mockReturnValue(rect(-430, 2000))
  act(() => {
    onZoomChanged?.()
    for (let i = 0; i < 4 && frames.size > 0; i += 1) {
      const batch = Array.from(frames.values())
      frames.clear()
      batch.forEach(fn => fn(0))
    }
  })
  expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('500')
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('70')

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
  expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('92')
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
    expect(edge.style.getPropertyValue('--sticky-prompt-edge')).toBe('152')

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

it('tracks inset shell origins, position-only pane moves, and Glass sash-drag freezes on the edge', async () => {
  const shell = window.document.createElement('div')
  shell.dataset.contribShell = ''
  const viewport = window.document.createElement('div')
  const content = window.document.createElement('div')
  const edge = window.document.createElement('div')
  shell.append(viewport, edge)
  viewport.append(content)
  window.document.body.append(shell)

  const group = window.document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  const prompt = window.document.createElement('div')
  prompt.dataset.slot = 'aui_user-message-root'
  prompt.style.top = '0px'
  const reply = window.document.createElement('div')
  group.append(prompt, reply)
  content.append(group)

  const shellRect = vi.spyOn(shell, 'getBoundingClientRect').mockReturnValue(rect(20, 760, 12))
  const viewportRect = vi.spyOn(viewport, 'getBoundingClientRect').mockReturnValue(rect(75, 500, 252))
  vi.spyOn(group, 'getBoundingClientRect').mockReturnValue(rect(75, 900, 252))
  vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(75, 60, 252))
  vi.spyOn(reply, 'getBoundingClientRect').mockReturnValue(rect(100, 700, 252))

  const frames = new Map<number, FrameRequestCallback>()
  let nextFrameId = 1
  const resizeCallbacks: ResizeObserverCallback[] = []
  const IntersectionStub = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  const ResizeStub = class {
    constructor(callback: ResizeObserverCallback) {
      resizeCallbacks.push(callback)
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }
  vi.stubGlobal('IntersectionObserver', IntersectionStub)
  vi.stubGlobal('ResizeObserver', ResizeStub)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    const id = nextFrameId++
    frames.set(id, callback)

    return id
  })
  vi.stubGlobal('cancelAnimationFrame', (id: number) => {
    frames.delete(id)
  })

  const flushFrames = () =>
    act(() => {
      for (let i = 0; i < 4 && frames.size > 0; i += 1) {
        const batch = Array.from(frames.values())
        frames.clear()
        batch.forEach(fn => fn(0))
      }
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

    // Inset shell (left=12, top=20) subtracted from viewport (left=252, top=75, edgeTop=60).
    expect(edge.style.getPropertyValue('--artwork-origin-x')).toBe('240px')
    expect(edge.style.getPropertyValue('--artwork-origin-y')).toBe('115px')
    expect(shellRect).toHaveBeenCalledTimes(1)

    // Steady-state scroll reuses the cached shell origin without re-measuring [data-contrib-shell].
    void act(() => viewport.dispatchEvent(new Event('scroll')))
    flushFrames()
    expect(shellRect).toHaveBeenCalledTimes(1)

    // Position-only pane move (e.g. horizontal flip) refreshes artwork origin via pane layout frame.
    viewportRect.mockReturnValue(rect(75, 500, 52))
    void act(() => $layoutTree.notify())
    flushFrames()
    expect(edge.style.getPropertyValue('--artwork-origin-x')).toBe('40px')

    // Sidebar-scope Glass uses window coordinates and freezes artwork origin while dragging a sash.
    window.document.documentElement.setAttribute('data-hermes-glass', '')
    window.document.documentElement.setAttribute('data-hermes-glass-scope', 'sidebar')
    void act(() => window.dispatchEvent(new Event('resize')))
    flushFrames()
    expect(edge.style.getPropertyValue('--artwork-origin-x')).toBe('52px')

    beginSashDrag()
    viewportRect.mockReturnValue(rect(75, 500, 180))
    // Multiline prompt rewraps taller during the drag: X stays frozen on the Glass panel while
    // Y advances with the prompt's new local edge offset.
    vi.spyOn(prompt, 'getBoundingClientRect').mockReturnValue(rect(75, 90, 180))
    void act(() => viewport.dispatchEvent(new Event('scroll')))
    flushFrames()
    expect(edge.style.getPropertyValue('--artwork-origin-x')).toBe('52px')
    expect(edge.style.getPropertyValue('--artwork-origin-y')).toBe('165px')
    expect(edge.style.getPropertyValue('--artwork-stage-offset-y')).toBe('90px')

    // Release republishes the new window-relative origin.
    endSashDrag()
    flushFrames()
    expect(edge.style.getPropertyValue('--artwork-origin-x')).toBe('180px')
    // Also exercise the real [data-tree-group] published-origin path used by geometry.ts:
    // moving both the group and viewport together during a sash drag keeps stageOffsetX invariant
    // so the edge stays locked to the frozen panel origin while still tracking prompt height.
    const treeGroup = window.document.createElement('div')
    treeGroup.dataset.treeGroup = 'workspace'
    treeGroup.style.setProperty('--artwork-origin-x', '252px')
    treeGroup.style.setProperty('--artwork-origin-y', '55px')
    const glassViewport = window.document.createElement('div')
    const glassContent = window.document.createElement('div')
    const glassEdge = window.document.createElement('div')
    treeGroup.append(glassViewport, glassEdge)
    glassViewport.append(glassContent)
    shell.append(treeGroup)

    const glassGroup = window.document.createElement('div')
    glassGroup.dataset.slot = 'aui_message-group'
    const glassPrompt = window.document.createElement('div')
    glassPrompt.dataset.slot = 'aui_user-message-root'
    glassPrompt.style.top = '0px'
    const glassReply = window.document.createElement('div')
    glassGroup.append(glassPrompt, glassReply)
    glassContent.append(glassGroup)

    const treeGroupRect = vi.spyOn(treeGroup, 'getBoundingClientRect').mockReturnValue(rect(55, 600, 252))
    const glassViewportRect = vi.spyOn(glassViewport, 'getBoundingClientRect').mockReturnValue(rect(75, 500, 252))
    vi.spyOn(glassGroup, 'getBoundingClientRect').mockReturnValue(rect(75, 900, 252))
    const glassPromptRect = vi.spyOn(glassPrompt, 'getBoundingClientRect').mockReturnValue(rect(75, 60, 252))
    vi.spyOn(glassReply, 'getBoundingClientRect').mockReturnValue(rect(100, 700, 252))

    renderHook(() =>
      useStickyPromptClip({
        contentRef: { current: glassContent },
        edgeRef: { current: glassEdge },
        paneVisible: true,
        rows: 'rows',
        scrollRef: { current: glassViewport }
      })
    )

    expect(glassEdge.style.getPropertyValue('--artwork-origin-x')).toBe('252px')
    expect(glassEdge.style.getPropertyValue('--artwork-origin-y')).toBe('135px')

    beginSashDrag()
    // Dragging the sidebar sash shifts both the group and viewport together while the panel's
    // published --artwork-origin-x stays frozen and the prompt rewraps 30px taller.
    treeGroupRect.mockReturnValue(rect(55, 600, 340))
    glassViewportRect.mockReturnValue(rect(75, 500, 340))
    glassPromptRect.mockReturnValue(rect(75, 90, 340))
    void act(() => glassViewport.dispatchEvent(new Event('scroll')))
    flushFrames()
    expect(glassEdge.style.getPropertyValue('--artwork-origin-x')).toBe('252px')
    expect(glassEdge.style.getPropertyValue('--artwork-origin-y')).toBe('165px')
    expect(glassEdge.style.getPropertyValue('--artwork-stage-offset-x')).toBe('0px')
    expect(glassEdge.style.getPropertyValue('--artwork-stage-offset-y')).toBe('110px')

    // Release: geometry.ts republishes the group's new --artwork-origin-x and the edge follows.
    treeGroup.style.setProperty('--artwork-origin-x', '340px')
    endSashDrag()
    flushFrames()
    expect(glassEdge.style.getPropertyValue('--artwork-origin-x')).toBe('340px')

    // Global navigation rail resize moves group + viewport together via ResizeObserver alone:
    // stageOffsetX must stay 0px (no stale groupLeft drift) and the edge tracks the new origin.
    treeGroup.style.setProperty('--artwork-origin-x', '320px')
    treeGroupRect.mockReturnValue(rect(55, 600, 320))
    glassViewportRect.mockReturnValue(rect(75, 500, 320))
    glassPromptRect.mockReturnValue(rect(75, 90, 320))
    void act(() => {
      resizeCallbacks.forEach(cb =>
        cb([{ target: glassViewport } as unknown as ResizeObserverEntry], {} as ResizeObserver)
      )
    })
    flushFrames()
    expect(glassEdge.style.getPropertyValue('--artwork-stage-offset-x')).toBe('0px')
    expect(glassEdge.style.getPropertyValue('--artwork-origin-x')).toBe('320px')

    // Switching Glass off switches immediately from window coords to inset-shell coords (320 - 12 = 308px).
    window.document.documentElement.removeAttribute('data-hermes-glass')
    window.document.documentElement.removeAttribute('data-hermes-glass-scope')
    await act(async () => {
      await Promise.resolve()
    })
    flushFrames()
    expect(glassEdge.style.getPropertyValue('--artwork-origin-x')).toBe('308px')
  } finally {
    window.document.documentElement.removeAttribute('data-hermes-glass')
    window.document.documentElement.removeAttribute('data-hermes-glass-scope')
    shell.remove()
  }
})
