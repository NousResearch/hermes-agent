// @vitest-environment jsdom
import type { PointerEvent as ReactPointerEvent } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group } from '../model'
import { $dropHint, $layoutTree, $treeDragging } from '../store'

import { rootEdgeAt, snapshotRootRect, startDragSession, startPaneDrag } from './drag-session'

const pointerDown = (target: HTMLElement, x = 0, y = 0) =>
  ({
    button: 0,
    clientX: x,
    clientY: y,
    currentTarget: target,
    pointerId: 7,
    preventDefault: () => undefined,
    stopPropagation: () => undefined,
    shiftKey: false
  }) as unknown as ReactPointerEvent<HTMLElement>

const move = (x: number, y: number, shift = false) =>
  window.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: x, clientY: y, shiftKey: shift }))

/** True when a fresh click reaches the page (not swallowed by a drag trap). */
const clickReachesPage = () => {
  const click = new MouseEvent('click', { bubbles: true, cancelable: true })

  document.body.dispatchEvent(click)

  return !click.defaultPrevented
}

const stubRect = (element: HTMLElement, box: { left: number; top: number; right: number; bottom: number }) => {
  element.getBoundingClientRect = () =>
    ({
      ...box,
      width: box.right - box.left,
      height: box.bottom - box.top,
      x: box.left,
      y: box.top
    }) as DOMRect
}

beforeEach(() => {
  document.body.innerHTML = ''
  document.body.className = ''
  document.body.style.cursor = ''
  document.body.style.userSelect = ''
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    callback(0)

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
})

afterEach(() => {
  document.body.innerHTML = ''
  document.body.className = ''
  vi.unstubAllGlobals()
  Reflect.deleteProperty(document, 'visibilityState')
  $dropHint.set(null)
  $treeDragging.set(null)
  $layoutTree.set(null)
})

describe('rootEdgeAt', () => {
  const root = { left: 100, top: 100, right: 900, bottom: 700 }

  it('reads the nearest outer band and ignores the middle and the outside', () => {
    expect(rootEdgeAt(root, 110, 400)).toBe('left')
    expect(rootEdgeAt(root, 890, 400)).toBe('right')
    expect(rootEdgeAt(root, 500, 110)).toBe('top')
    expect(rootEdgeAt(root, 500, 690)).toBe('bottom')
    expect(rootEdgeAt(root, 500, 400)).toBeNull()
    expect(rootEdgeAt(root, 95, 400)).toBeNull()
    expect(rootEdgeAt(root, 905, 400)).toBeNull()
  })

  it('resolves corners deterministically and accepts a widened band', () => {
    expect(rootEdgeAt(root, 105, 105)).toBe('left')
    expect(rootEdgeAt(root, 500, 400, 1000)).toBe('top')
  })
})

describe('snapshotRootRect', () => {
  it('prefers the real layout root', () => {
    const root = document.createElement('div')

    root.dataset.slot = 'layout-tree'
    document.body.append(root)
    stubRect(root, { left: 0, top: 10, right: 1200, bottom: 800 })

    expect(snapshotRootRect([])).toEqual({ left: 0, top: 10, right: 1200, bottom: 800 })
  })

  it('falls back to the union of zone rects before the root lays out', () => {
    const zones = [
      { id: 'a', rect: { left: 10, top: 20, right: 100, bottom: 200 } },
      { id: 'b', rect: { left: 50, top: 0, right: 200, bottom: 150 } }
    ]

    expect(snapshotRootRect(zones)).toEqual({ left: 10, top: 0, right: 200, bottom: 200 })
    expect(snapshotRootRect([])).toBeNull()
  })

  it('converts a zoomed root box into layout pixels for the fixed sheet', () => {
    const root = document.createElement('div')

    root.dataset.slot = 'layout-tree'
    document.body.append(root)
    stubRect(root, { left: 0, top: 0, right: 1000, bottom: 800 })
    Object.defineProperty(root, 'currentCSSZoom', { configurable: true, value: 2 })

    expect(snapshotRootRect([])).toEqual({ left: 0, top: 0, right: 500, bottom: 400 })
  })
})

describe('drag session teardown', () => {
  const mountHandle = () => {
    const handle = document.createElement('div')

    handle.setPointerCapture = vi.fn()
    handle.releasePointerCapture = vi.fn()
    document.body.append(handle)

    return handle
  }

  it.each([
    ['blur', () => window.dispatchEvent(new Event('blur'))],
    [
      'visibilitychange',
      () => {
        Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' })
        document.dispatchEvent(new Event('visibilitychange'))
      }
    ]
  ])('aborts on %s and leaves no stuck chrome', (_name, loseFocus) => {
    const handle = mountHandle()
    const onEngage = vi.fn()
    const onCommit = vi.fn()
    const onEnd = vi.fn()

    startDragSession(pointerDown(handle), {
      onEngage,
      onCommit,
      onEnd,
      resolveMove: () => ({ kind: 'group', groupId: 'g1', groupIds: ['g1'], pos: 'center' })
    })
    move(50, 50)

    expect(onEngage).toHaveBeenCalledTimes(1)
    expect(document.body.style.cursor).toBe('grabbing')
    expect(document.body.style.userSelect).toBe('none')
    expect(document.body.classList.contains('guest-pointer-lock')).toBe(true)

    loseFocus()

    expect(onEnd).toHaveBeenCalledTimes(1)
    expect(onCommit).not.toHaveBeenCalled()
    expect(document.body.style.cursor).toBe('')
    expect(document.body.style.userSelect).toBe('')
    expect(document.body.classList.contains('guest-pointer-lock')).toBe(false)
    // A focus/capture loss is not followed by this gesture's synthetic click;
    // arming the click trap would eat the user's next real click on return.
    expect(clickReachesPage()).toBe(true)
  })

  it('keeps the click trap for an Escape abort (the release click is ours)', () => {
    const handle = mountHandle()
    const onEnd = vi.fn()

    startDragSession(pointerDown(handle), {
      onEnd,
      onEngage: () => undefined,
      resolveMove: () => ({ kind: 'group', groupId: 'g1', groupIds: ['g1'], pos: 'center' })
    })
    move(50, 50)
    window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape' }))

    expect(onEnd).toHaveBeenCalledTimes(1)
    expect(clickReachesPage()).toBe(false)
  })

  it('aborts and hides the root-edge sheet when pointer capture is lost', () => {
    const root = document.createElement('div')

    root.dataset.slot = 'layout-tree'
    document.body.append(root)
    stubRect(root, { left: 0, top: 0, right: 1000, bottom: 800 })

    const zone = document.createElement('div')

    zone.dataset.treeGroup = 'g1'
    root.append(zone)
    stubRect(zone, { left: 0, top: 0, right: 1000, bottom: 800 })

    const handle = document.createElement('div')

    handle.setPointerCapture = vi.fn()
    handle.releasePointerCapture = vi.fn()
    root.append(handle)

    startPaneDrag('pane-a', pointerDown(handle), undefined, undefined, 'Pane')
    move(10, 400)

    expect($dropHint.get()).toMatchObject({ kind: 'root-edge', edge: 'left' })
    expect(document.querySelector('[data-tree-root-edge-sheet]')).not.toBeNull()

    handle.dispatchEvent(new Event('lostpointercapture', { bubbles: true }))

    expect(document.querySelector('[data-tree-root-edge-sheet]')).toBeNull()
    expect($dropHint.get()).toBeNull()
    expect($treeDragging.get()).toBeNull()
    expect(document.body.style.cursor).toBe('')
  })

  const mountPaneLayout = () => {
    const root = document.createElement('div')

    root.dataset.treeRoot = 'layout'
    root.setAttribute('data-slot', 'layout-tree')
    document.body.appendChild(root)
    stubRect(root, { left: 0, top: 0, right: 800, bottom: 600 })

    const groupEl = document.createElement('div')

    groupEl.dataset.treeGroup = 'g1'
    root.append(groupEl)
    stubRect(groupEl, { left: 0, top: 0, right: 800, bottom: 600 })

    const handle = document.createElement('div')

    handle.setPointerCapture = vi.fn()
    handle.releasePointerCapture = vi.fn()
    root.append(handle)

    return handle
  }

  it('does not claim the root edge while Shift spans zones', () => {
    const handle = mountPaneLayout()

    $layoutTree.set(group(['pane-a', 'pane-b'], { id: 'g1' }))
    startPaneDrag('pane-a', pointerDown(handle), undefined, undefined, 'Pane')
    move(10, 300, true)

    expect($dropHint.get()).toMatchObject({ kind: 'group' })
    expect(document.querySelector('[data-tree-root-edge-sheet]')).toBeNull()
  })

  it('does not paint a root-edge sheet when the drag carries the whole tree', () => {
    const handle = mountPaneLayout()

    $layoutTree.set(group(['pane-a'], { id: 'g1' }))
    startPaneDrag('pane-a', pointerDown(handle), undefined, undefined, 'Pane')
    move(10, 300)

    expect($dropHint.get()).toMatchObject({ kind: 'group' })
    expect(document.querySelector('[data-tree-root-edge-sheet]')).toBeNull()
  })
})
