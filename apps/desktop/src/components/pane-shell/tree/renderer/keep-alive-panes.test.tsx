import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { createElement, useEffect } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'

import { PANE_TOGGLE_REVEAL_EVENT } from '../..'
import { usePaneGroup, usePaneLifecycle, usePaneVisible } from '../../pane-visibility'
import { toggleExpandedPane } from '../expanded-pane'
import { group, type LayoutNode, split } from '../model'
import { setTreePaneParked, startTreePaneBody, startTreePaneOffscreen } from '../parked-panes'
import {
  $activeTreeGroup,
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $hoveredTreeGroup,
  $layoutTree,
  $narrowViewport,
  $treePaneEpochs,
  reloadTreePane
} from '../store'
import { $routeCollapsedPanes } from '../store-route-collapse'

import { snapshotZones } from './drag-session'

import { LayoutTreeRoot } from '.'

// A native guest has a lifetime beyond React. DOM identity alone misses a
// detach/reparent (even moveBefore destroys Electron's webview guest).
const disconnected: HTMLElement[] = []

class LiveGuest extends HTMLElement {
  disconnectedCallback() {
    disconnected.push(this)
  }
}
customElements.define('pane-live-guest', LiveGuest)

// jsdom has no layout. Deliver real observer notifications to the production
// shared observer; the browser harness separately checks CSS anchor geometry.
const observers = new Set<ResizeObserverProbe>()

class ResizeObserverProbe {
  targets = new Set<Element>()
  constructor(readonly callback: ResizeObserverCallback) {
    observers.add(this)
  }
  observe(target: Element) {
    this.targets.add(target)
  }
  unobserve(target: Element) {
    this.targets.delete(target)
  }
  disconnect() {
    this.targets.clear()
  }
}

function resize(target: HTMLElement, width: number, height: number) {
  const size = { inlineSize: width, blockSize: height }

  const entry: ResizeObserverEntry = {
    target,
    contentRect: new DOMRectReadOnly(0, 0, width, height),
    borderBoxSize: [size],
    contentBoxSize: [size],
    devicePixelContentBoxSize: [size]
  }

  for (const observer of observers) {
    if (observer.targets.has(target)) {
      observer.callback([entry], observer)
    }
  }
}

const disposers: (() => void)[] = []
const mounts = new Map<string, number>()
const unmounts = new Map<string, number>()
const renders = new Map<string, number>()

function registerPane(id: string, keepAlive = true, data: Record<string, unknown> = {}) {
  function Probe() {
    const groupId = usePaneGroup()
    const visible = usePaneVisible()
    const lifecycle = usePaneLifecycle()
    renders.set(id, (renders.get(id) ?? 0) + 1)
    useEffect(() => {
      mounts.set(id, (mounts.get(id) ?? 0) + 1)

      return () => {
        unmounts.set(id, (unmounts.get(id) ?? 0) + 1)
      }
    }, [])

    return createElement(
      'pane-live-guest',
      {
        'data-guest': id,
        'data-group': groupId,
        'data-visible': String(visible),
        'data-lifecycle': lifecycle
      },
      <input defaultValue="original" />
    )
  }

  const dispose = registry.register({
    area: 'panes',
    id,
    title: id,
    data: { ...data, lifecycleKeepAlive: keepAlive },
    render: Probe
  })

  disposers.push(dispose)

  return dispose
}

function setTree(tree: LayoutNode | null) {
  act(() => $layoutTree.set(tree))
}

const guest = (id = 'live') => document.querySelector<HTMLElement>(`[data-guest="${id}"]`)

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', ResizeObserverProbe)
  stubMenuDomApis()
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  $hiddenTreePanes.set(new Set())
  $dismissedPanes.set(new Set())
  $collapsedTreeSides.set(new Set())
  $routeCollapsedPanes.set(new Set())
  $treePaneEpochs.set({})
  $narrowViewport.set(false)
  disconnected.length = 0
  mounts.clear()
  unmounts.clear()
  renders.clear()
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $layoutTree.set(null)
  vi.unstubAllGlobals()
})

it('keeps a live body continuously connected across replacement IDs, ancestry and missing placement', () => {
  registerPane('live')
  registerPane('plain', false)
  setTree(group(['live'], { id: 'original' }))
  render(<LayoutTreeRoot />)
  const page = guest()!
  const input = page.querySelector('input')!
  input.value = 'unsaved page state'

  setTree(
    split('row', [
      group(['plain'], { id: 'chat' }),
      split('column', [group(['live'], { id: 'replacement' }), group([], { id: 'empty' })])
    ])
  )
  expect(guest()).toBe(page)
  expect(page.dataset.group).toBe('replacement')
  expect(page.dataset.visible).toBe('true')
  expect(input.value).toBe('unsaved page state')

  setTree(group(['plain'], { id: 'other-layout' }))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')
  expect(page.dataset.lifecycle).toBe('hot-hidden')
  expect(page.closest('[data-pane-hidden]')?.hasAttribute('inert')).toBe(true)

  setTree(group(['live'], { id: 'minimized-replacement', minimized: true }))
  expect(guest()).toBe(page)
  expect(page.dataset.group).toBe('minimized-replacement')
  expect(page.dataset.visible).toBe('false')

  setTree(null)
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')

  setTree(group(['live'], { id: 'restored' }))
  expect(guest()).toBe(page)
  expect(page.dataset.group).toBe('restored')
  expect(page.closest('[data-pane-hidden]')).toBeNull()
  expect(mounts.get('live')).toBe(1)
  expect(unmounts.get('live') ?? 0).toBe(0)
  expect(disconnected).not.toContain(page)
})

it('starts only the body asked for off screen, hidden and laid out, and shows that same body later', () => {
  setTreePaneParked('restored', true)
  registerPane('restored')
  startTreePaneOffscreen('live')
  registerPane('live')
  registerPane('plain', false)
  setTree(group(['plain'], { id: 'chat' }))
  render(<LayoutTreeRoot />)

  const page = guest()!
  const host = page.closest<HTMLElement>('[data-pane-host]')!
  expect(page.dataset.visible).toBe('false')
  expect(host.hasAttribute('inert')).toBe(true)
  expect(host.style.width).toContain('1280px')
  // A restored tab parked before it was ever shown still waits to be shown.
  expect(guest('restored')).toBeNull()

  act(() => setTreePaneParked('live', false))
  setTree(group(['live'], { id: 'shown' }))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('true')
  expect(mounts.get('live')).toBe(1)
  act(() => setTreePaneParked('restored', false))
})

it('starts a docked body behind another tab, and keeps it laid out until it is shown', () => {
  registerPane('files', false)
  registerPane('live')
  setTree(group(['files', 'live'], { active: 'files', id: 'side' }))
  render(<LayoutTreeRoot />)
  expect(guest()).toBeNull()

  act(() => startTreePaneBody('live'))
  const page = guest()!
  const host = page.closest<HTMLElement>('[data-pane-host]')!
  // The slot reports itself again when the panel changes; still never shown.
  setTree(group(['files', 'live', 'extra'], { active: 'files', id: 'side-2' }))
  expect(page.dataset.visible).toBe('false')
  expect(host.style.width).toContain('1280px')

  setTree(group(['files', 'live'], { active: 'live', id: 'side-2' }))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('true')
  expect(mounts.get('live')).toBe(1)
  act(() => setTreePaneParked('live', false))
})

it('marks a hidden keep-alive host with data-pane-hidden and clears it when active', () => {
  registerPane('live')
  registerPane('plain', false)
  setTree(group(['live', 'plain'], { id: 'zone', active: 'live' }))
  render(<LayoutTreeRoot />)
  const page = guest()!
  const host = page.closest<HTMLElement>('[data-pane-host]')!

  // Active: no marker, no inert — CSS pauses nothing and the hidden-pane
  // document lookups may see this pane's surface.
  expect(host.hasAttribute('data-pane-hidden')).toBe(false)
  expect(host.hasAttribute('inert')).toBe(false)

  setTree(group(['live', 'plain'], { id: 'zone', active: 'plain' }))
  expect(guest()).toBe(page)
  expect(host.hasAttribute('data-pane-hidden')).toBe(true)
  expect(host.hasAttribute('inert')).toBe(true)

  setTree(group(['live', 'plain'], { id: 'zone', active: 'live' }))
  expect(guest()).toBe(page)
  expect(host.hasAttribute('data-pane-hidden')).toBe(false)
  expect(host.hasAttribute('inert')).toBe(false)
})

// `inert` does not move focus off an element that already holds it: a hidden
// session's kept Browser would keep taking the keystrokes meant for the chat
// now on screen. A host going hidden hands focus back to the document.
it('releases focus held inside a live body when its host is hidden', () => {
  registerPane('live')
  registerPane('plain', false)
  setTree(group(['live'], { id: 'shown' }))
  render(<LayoutTreeRoot />)
  const page = guest()!
  const input = page.querySelector('input')!
  const doc = page.ownerDocument

  input.focus()
  expect(doc.activeElement).toBe(input)

  setTree(group(['plain'], { id: 'other-session' }))
  expect(guest()).toBe(page)
  expect(page.closest('[data-pane-hidden]')?.hasAttribute('inert')).toBe(true)
  expect(page.contains(doc.activeElement)).toBe(false)

  // Focus elsewhere is not the hidden host's to take: hiding again leaves it.
  setTree(group(['live'], { id: 'shown-again' }))
  const outside = doc.createElement('button')
  doc.body.append(outside)
  outside.focus()
  setTree(group(['plain'], { id: 'other-session-again' }))
  expect(doc.activeElement).toBe(outside)
  outside.remove()
})

it('destroys removed contributions and does not revive their old activation on re-registration', () => {
  const remove = registerPane('live')
  registerPane('plain', false)
  setTree(group(['live', 'plain'], { id: 'zone' }))
  render(<LayoutTreeRoot />)
  const page = guest()!
  setTree(group(['live', 'plain'], { active: 'plain', id: 'zone' }))
  act(remove)
  expect(guest()).toBeNull()
  expect(unmounts.get('live')).toBe(1)
  expect(disconnected).toContain(page)
  act(() => {
    registerPane('live')
  })
  expect(guest()).toBeNull()
  setTree(group(['live', 'plain'], { active: 'live', id: 'zone' }))
  expect(guest()).not.toBe(page)
  expect(mounts.get('live')).toBe(2)
})

it('gates hidden side guests without mounting never-activated tabs or disconnecting live ones', () => {
  registerPane('live')
  registerPane('background')
  disposers.push(
    registry.register({
      area: 'panes',
      id: 'workspace',
      data: { placement: 'main' },
      render: () => <div />
    })
  )
  setTree(split('row', [group(['workspace']), group(['live', 'background'], { id: 'side' })]))
  $collapsedTreeSides.set(new Set(['right']))
  render(<LayoutTreeRoot />, { wrapper: MemoryRouter })
  expect(guest()).toBeNull()
  act(() => $collapsedTreeSides.set(new Set()))
  const page = guest()!
  expect(page).not.toBeNull()
  expect(guest('background')).toBeNull()
  act(() => $collapsedTreeSides.set(new Set(['right'])))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')
  expect(page.closest('[data-pane-hidden]')?.hasAttribute('inert')).toBe(true)
  act(() => $collapsedTreeSides.set(new Set()))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('true')
  expect(disconnected).not.toContain(page)
})

it('hides a live guest whose zone the route collapses, keeping it connected for the way back', () => {
  registerPane('live')
  disposers.push(
    registry.register({
      area: 'panes',
      id: 'workspace',
      data: { placement: 'main' },
      render: () => <div />
    })
  )
  setTree(split('row', [group(['workspace']), group(['live'], { id: 'side' })]))
  render(<LayoutTreeRoot />, { wrapper: MemoryRouter })
  const page = guest()!
  expect(page.dataset.visible).toBe('true')

  // A page: the zone is display:none but its slot stays mounted, so the host must hide itself.
  act(() => $routeCollapsedPanes.set(new Set(['live'])))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')
  expect(page.closest('[data-pane-hidden]')?.hasAttribute('inert')).toBe(true)

  act(() => $routeCollapsedPanes.set(new Set()))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('true')
  expect(disconnected).not.toContain(page)
  expect(unmounts.get('live') ?? 0).toBe(0)
})

it('routes DOM group targeting to the new zone without adding duplicate drop zones', () => {
  registerPane('live')
  registerPane('plain', false)
  setTree(group(['live'], { id: 'old-zone' }))
  render(<LayoutTreeRoot />)
  const page = guest()!
  setTree(split('row', [group(['plain'], { id: 'other' }), group(['live'], { id: 'new-zone', tabStrip: 'always' })]))
  expect(page.closest('[data-tree-group]')?.getAttribute('data-tree-group')).toBe('new-zone')
  expect(page.closest('[data-zone-header]')).not.toBeNull()
  fireEvent.pointerDown(page)
  expect($activeTreeGroup.get()).toBe('new-zone')
  fireEvent.pointerOver(page)
  expect($hoveredTreeGroup.get()).toBe('new-zone')
  expect(
    snapshotZones()
      .map(zone => zone.id)
      .sort()
  ).toEqual(['new-zone', 'other'])
})

it('reloads only the explicit epoch target, even while it is hidden', () => {
  registerPane('live')
  registerPane('other')
  setTree(split('row', [group(['live']), group(['other'])]))
  render(<LayoutTreeRoot />)
  const page = guest()!
  const other = guest('other')!
  const host = page.parentElement
  act(() => $hiddenTreePanes.set(new Set(['live'])))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')
  act(() => reloadTreePane('live'))
  expect(guest()).not.toBe(page)
  expect(guest()!.parentElement).toBe(host)
  expect(guest('other')).toBe(other)
  expect(mounts.get('live')).toBe(2)
  expect(unmounts.get('live')).toBe(1)
  expect(disconnected).toContain(page)
  expect(disconnected).not.toContain(other)
})

it('keeps live tabs outside the bounded cache while ordinary tabs still park', () => {
  registerPane('live')

  for (const id of ['a', 'b', 'c', 'd']) {
    registerPane(id, false)
  }

  const panes = ['live', 'a', 'b', 'c', 'd']
  setTree(group(panes, { id: 'zone' }))
  render(<LayoutTreeRoot />)
  const page = guest()!

  for (const active of ['a', 'b', 'c', 'd']) {
    setTree(group(panes, { id: 'zone', active }))
  }

  expect(guest()).toBe(page)
  expect(page.dataset.lifecycle).toBe('hot-hidden')
  expect(guest('a')).toBeNull()
  expect(guest('d')).not.toBeNull()
  setTree(group(panes, { id: 'zone', active: 'd', minimized: true }))
  expect(guest()).toBe(page)
  expect(guest('d')).toBeNull()
  expect(disconnected).not.toContain(page)
})

it('remembers the last visible viewport without rerendering a live guest on resize', () => {
  registerPane('live')
  setTree(group(['live'], { id: 'zone' }))
  render(<LayoutTreeRoot />)
  const page = guest()!
  const host = page.closest<HTMLElement>('[data-pane-host]')!
  const priorRenders = renders.get('live')
  act(() => resize(host, 640, 480))
  expect(renders.get('live')).toBe(priorRenders)
  expect(host.style.getPropertyValue('--pane-kept-width')).toBe('640px')
  expect(host.style.getPropertyValue('--pane-kept-height')).toBe('480px')
  setTree(group([], { id: 'absent' }))
  act(() => resize(host, 0, 0))
  expect(host.style.getPropertyValue('--pane-kept-width')).toBe('640px')
  expect(host.style.getPropertyValue('--pane-kept-height')).toBe('480px')
  expect(host.style.width).toBe('var(--pane-kept-width, 0px)')
  expect(host.style.height).toBe('var(--pane-kept-height, 0px)')
  expect(guest()).toBe(page)
})

it('uses the same live guest when a collapsible pane moves into the narrow overlay', () => {
  registerPane('live', true, { collapsible: true, placement: 'right' })
  registerPane('workspace', false, { placement: 'main' })
  setTree(split('row', [group(['workspace']), group(['live'], { id: 'side' })]))
  render(<LayoutTreeRoot />, { wrapper: MemoryRouter })
  const page = guest()!
  act(() => $narrowViewport.set(true))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')
  fireEvent(window, new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'live', mode: 'open' } }))
  expect(document.querySelectorAll('[data-guest="live"]')).toHaveLength(1)
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('true')
  fireEvent(window, new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'live', mode: 'close' } }))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('false')
  // A hover reveal must treat the overlay chrome and its sibling guest as
  // one hover boundary, but leaving BOTH still dismisses it.
  fireEvent.mouseEnter(document.querySelector('.absolute.inset-y-0.z-30')!)
  const chrome = document.querySelector('[data-narrow-overlay]')!
  const host = page.closest('[data-pane-host]')!
  fireEvent.mouseLeave(chrome, { relatedTarget: host })
  expect(page.dataset.visible).toBe('true')
  fireEvent.mouseLeave(host, { relatedTarget: chrome })
  expect(page.dataset.visible).toBe('true')
  fireEvent.mouseLeave(host, { relatedTarget: document.body })
  expect(page.dataset.visible).toBe('false')
  act(() => $narrowViewport.set(false))
  expect(guest()).toBe(page)
  expect(page.dataset.visible).toBe('true')
  expect(disconnected).not.toContain(page)
})

it('grows a zone over the layout without moving its body, and Escape restores it', () => {
  registerPane('live')
  registerPane('plain', false)
  setTree(split('row', [group(['plain'], { id: 'chat' }), group(['live'], { id: 'side' })]))
  render(<LayoutTreeRoot />)
  const page = guest()!
  const host = page.closest<HTMLElement>('[data-pane-host]')!
  const chat = window.document.querySelector('[data-tree-group="chat"]')!

  act(() => toggleExpandedPane('live', () => false))
  expect(window.document.querySelector('[data-pane-expanded]')?.getAttribute('data-tree-group')).toBe('side')
  expect(host.classList.contains('fixed')).toBe(true)
  expect(chat.hasAttribute('inert')).toBe(true)

  fireEvent.keyDown(window, { key: 'Escape' })
  expect(window.document.querySelector('[data-pane-expanded]')).toBeNull()
  expect(host.classList.contains('fixed')).toBe(false)
  expect(chat.hasAttribute('inert')).toBe(false)
  expect(guest()).toBe(page)
  expect(disconnected).not.toContain(page)
})

// Chromium keeps a removed <webview> as its focused page, and the next one then never gets the focus.
it('gives up focus before a closed body leaves the document', () => {
  const dispose = registerPane('live')
  setTree(group(['live'], { id: 'side' }))
  render(<LayoutTreeRoot />)
  const input = guest()!.querySelector('input')!
  const left: boolean[] = []
  input.focus()
  input.addEventListener('blur', () => left.push(input.isConnected))

  act(() => dispose())

  expect(guest()).toBeNull()
  expect(left).toEqual([true])
})

// The browser scrolls the app's `overflow: hidden` root to show a focused chat that does not fit.
it('holds the shell still while a zone fills it, and returns the scroll offset', () => {
  registerPane('live')
  setTree(group(['live'], { id: 'side' }))
  const { container } = render(<LayoutTreeRoot />)
  container.style.overflow = 'hidden'
  container.scrollLeft = 350

  act(() => toggleExpandedPane('live', () => false))
  expect(container.scrollLeft).toBe(0)
  expect(container.style.overflow).toBe('clip')

  act(() => toggleExpandedPane('live', () => false))
  expect(container.scrollLeft).toBe(350)
  expect(container.style.overflow).toBe('hidden')
})

it('takes focus, keys and the screen reader from everything a grown zone covers, and keeps it running', () => {
  $shellChoice.set(true)
  registerPane('live')
  registerPane('shell')
  setTree(split('row', [group(['shell'], { id: 'band' }), group(['live'], { id: 'side' })]))
  render(<LayoutTreeRoot />)
  const covered = guest('shell')!
  const host = covered.closest<HTMLElement>('[data-pane-host]')!
  const input = covered.querySelector('input')!
  const divider = window.document.querySelector('[role="separator"]')!
  input.focus()

  act(() => toggleExpandedPane('live', () => false))
  expect(host.hasAttribute('inert') && host.getAttribute('aria-hidden')).toBe('true')
  expect(window.document.activeElement).not.toBe(input)
  expect(divider.hasAttribute('inert')).toBe(true)
  expect(guest('live')!.closest('[data-pane-host]')!.hasAttribute('inert')).toBe(false)
  // Still a visible pane for its own content: nothing pauses, unmounts or reloads.
  expect([covered.dataset.visible, covered.dataset.lifecycle]).toEqual(['true', 'visible'])
  expect(host.hasAttribute('data-pane-hidden')).toBe(false)

  act(() => toggleExpandedPane('live', () => false))
  expect(host.hasAttribute('inert')).toBe(false)
  expect(divider.hasAttribute('inert')).toBe(false)
  expect(guest('shell')).toBe(covered)
  expect(disconnected).not.toContain(covered)
})

// Terminal is not collapsible, so its zone stays in the grid of a narrow window with the Browser's tab in it.
it('keeps a sheet page on screen when it grows while its docked zone is still in the grid', () => {
  registerPane('live', true, { collapsible: true, placement: 'right' })
  registerPane('terminal', false, { placement: 'right' })
  registerPane('workspace', false, { placement: 'main' })
  setTree(
    split('row', [group(['workspace']), group(['live', 'terminal'], { active: 'live', id: 'side' })])
  )
  render(<LayoutTreeRoot />, { wrapper: MemoryRouter })
  act(() => $narrowViewport.set(true))
  fireEvent(window, new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'live', mode: 'open' } }))
  const page = guest()!
  expect(page.dataset.visible).toBe('true')

  act(() => toggleExpandedPane('live', () => false))
  expect(page.dataset.visible).toBe('true')
  act(() => toggleExpandedPane('live', () => false))
  expect(page.dataset.visible).toBe('true')

  fireEvent(window, new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id: 'live', mode: 'close' } }))
  expect(page.dataset.visible).toBe('false')
  act(() => $narrowViewport.set(false))
  expect(page.dataset.visible).toBe('true')
  expect(guest()).toBe(page)
})
