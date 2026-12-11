import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group, split } from '../model'
import { $dropHint, $hiddenTreePanes, $layoutTree, $treeDragging } from '../store'
import { $tabSelection } from '../tab-selection'

import { LayoutTreeRoot } from '.'

/**
 * The drop-target contract, end to end through a real pointer drag:
 *
 *  - a zone holding ONLY the dragged block is not a target: the resolver never
 *    names it and its sheet never paints, so dragging the lone pane of a side
 *    panel can't hollow out the neighbouring zone's sheet;
 *  - a zone the pointer is INSIDE outranks one it is merely NEAR: the 20px
 *    FancyZones seam capture must not let the side panel hijack a drop made
 *    inside the chat at its right edge (the reported "right side is missing");
 *  - the whole tab block moves together: a selection spanning every pane of the
 *    source zone drains it exactly like a lone pane.
 *
 * jsdom has no layout, so every geometry read is served from `rects`.
 */

interface Box {
  left: number
  top: number
  right: number
  bottom: number
}

const CHAT: Box = { bottom: 600, left: 0, right: 800, top: 0 }
const TOOLS: Box = { bottom: 600, left: 800, right: 1100, top: 0 }
/** The tab strip band of the tool zone (the drag starts inside it). */
const TOOLS_STRIP: Box = { bottom: 36, left: 800, right: 1100, top: 0 }

function domRect(box: Box): DOMRect {
  return {
    bottom: box.bottom,
    height: box.bottom - box.top,
    left: box.left,
    right: box.right,
    toJSON: () => ({}),
    top: box.top,
    width: box.right - box.left,
    x: box.left,
    y: box.top
  } as DOMRect
}

/** Tab geometry: 80px wide, 28px tall, laid out left to right from the zone's own left edge. */
function tabBox(zone: Box, index: number): Box {
  const left = zone.left + 8 + index * 84

  return { bottom: zone.top + 36, left, right: left + 80, top: zone.top + 8 }
}

let disposers: (() => void)[] = []

function mountTree(sidePanes: string[]) {
  const tree = split(
    'row',
    [
      group(['chat'], { active: 'chat', id: 'chat' }),
      group(sidePanes, { active: sidePanes[0], id: 'tools', tabStrip: 'always' })
    ],
    [1, 300],
    'root'
  )

  $layoutTree.set(tree)

  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        <LayoutTreeRoot />
      </I18nProvider>
    </MemoryRouter>
  )
}

const tab = (zone: string, paneId: string) =>
  globalThis.document.querySelector<HTMLElement>(`[data-tree-group="${zone}"] [data-tree-tab="${paneId}"]`)

const sheet = (zone: string) => globalThis.document.querySelector(`[data-tree-group="${zone}"] > .z-40`)

/** Press the pane's tab, cross the drag threshold inside the strip, then land on `to`. */
async function dragTab(paneId: string, to: { x: number; y: number }) {
  const start = tab('tools', paneId)

  expect(start, `tab ${paneId}`).toBeTruthy()

  const box = tabBox(TOOLS, ['files', 'notes', 'browser'].indexOf(paneId))
  fireEvent.pointerDown(start!, {
    button: 0,
    clientX: box.left + 40,
    clientY: box.top + 14,
    pointerId: 1,
    pointerType: 'mouse'
  })
  await flush()
  fireEvent.pointerMove(window, { clientX: box.left + 40, clientY: 52, pointerId: 1, pointerType: 'mouse' })
  await flush()
  fireEvent.pointerMove(window, { clientX: to.x, clientY: to.y, pointerId: 1, pointerType: 'mouse' })
  await flush()
}

async function flush() {
  await act(async () => {
    await Promise.resolve()
  })
}

beforeAll(() => {
  stubResizeObserver()
  stubMenuDomApis()
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
    queueMicrotask(() => cb(0))

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.setPointerCapture ??= () => undefined
  Element.prototype.releasePointerCapture ??= () => undefined
})

beforeEach(() => {
  $dropHint.set(null)
  $treeDragging.set(null)
  $tabSelection.set(null)
  $hiddenTreePanes.set(new Set())
  window.localStorage.clear()
  disposers = ['chat', 'files', 'notes', 'browser'].map(id =>
    registry.register({
      area: 'panes',
      data: { placement: id === 'chat' ? 'main' : 'right' },
      id,
      render: () => null,
      title: id
    })
  )
  // jsdom has no layout: hand every geometry read its authored box.
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    if (this.dataset.treeGroup === 'chat') {
      return domRect(CHAT)
    }

    if (this.dataset.treeGroup === 'tools') {
      return domRect(TOOLS)
    }

    if (this.dataset.zoneTabstrip === 'tools') {
      return domRect(TOOLS_STRIP)
    }

    const paneId = this.dataset.treeTab

    if (paneId) {
      return domRect(tabBox(TOOLS, ['files', 'notes', 'browser'].indexOf(paneId)))
    }

    return domRect({ bottom: 0, left: 0, right: 0, top: 0 })
  })
})

afterEach(() => {
  fireEvent.pointerCancel(window, { pointerId: 1 })
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $layoutTree.set(null)
  $dropHint.set(null)
  $treeDragging.set(null)
  $tabSelection.set(null)
  vi.restoreAllMocks()
})

describe('zone drop targets', () => {
  it('targets the neighbouring zone over the seam when the source zone holds only the dragged pane', async () => {
    mountTree(['files'])

    await dragTab('files', { x: CHAT.right - 4, y: 300 })

    // The pointer is INSIDE the chat: its right edge is the drop, not the tool
    // panel's left edge the 20px seam capture used to win with.
    expect($dropHint.get()).toMatchObject({ groupId: 'chat', groupIds: ['chat'], pos: 'right' })
    expect($treeDragging.get()).toBe('files')
    // The drained source paints no sheet at all.
    expect(sheet('tools')).toBeNull()
    expect(sheet('chat')).toBeTruthy()
  })

  it('refuses its own body — a lone pane has nowhere to land there', async () => {
    mountTree(['files'])

    await dragTab('files', { x: 950, y: 300 })

    expect($dropHint.get()).toBeNull()
    expect(sheet('tools')).toBeNull()
    // The chat still advertises itself as an idle zone.
    expect(sheet('chat')).toBeTruthy()
  })

  it('keeps the tool panel as a target while a pane of it stays behind', async () => {
    mountTree(['files', 'notes'])

    await dragTab('files', { x: 950, y: 300 })

    expect($dropHint.get()).toMatchObject({ groupId: 'tools' })
    expect(sheet('tools')).toBeTruthy()

    fireEvent.pointerCancel(window, { pointerId: 1 })
    await dragTab('files', { x: CHAT.right - 4, y: 300 })

    expect($dropHint.get()).toMatchObject({ groupId: 'chat', pos: 'right' })
  })

  it('drains the source zone when a selection spanning all of it moves together', async () => {
    mountTree(['files', 'notes'])
    $tabSelection.set({ anchor: 'files', groupId: 'tools', ids: new Set(['files', 'notes']) })

    await dragTab('files', { x: 950, y: 300 })

    expect($dropHint.get()).toBeNull()
    expect(sheet('tools')).toBeNull()
  })
})
