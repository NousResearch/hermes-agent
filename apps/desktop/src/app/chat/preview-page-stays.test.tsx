import '@/store/session-states'

import { act, cleanup, render } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { findGroupOfPane, group } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  declareDefaultTree,
  moveTreePane,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { rememberForward } from '@/lib/preview-origin'
import { startGuestAt } from '@/lib/preview-reach'
import { noteBrowserPage } from '@/store/browser-pages'
import {
  $previewTabs,
  $visiblePreviewTabs,
  commitBrowserTabLocation,
  dropPreviewTabsForProfile,
  getPreviewScope,
  newBrowserTab,
  openPreview,
  popOutBrowserTab,
  previewTabIdsVisibleTo,
  previewTabOwnerProfile,
  previewTabsFor,
  setPreviewScope,
  setPreviewTabPinned
} from '@/store/preview'
import { watchPreviewDraftScope } from '@/store/preview-draft-scope'
import { ownerIdentity } from '@/store/preview-ownership'
import { $activeGatewayProfile, $newChatRoute } from '@/store/profile'
import { $activeSessionId, $connection, $selectedStoredSessionId, setSessionOwnerHint } from '@/store/session'

import { publishCreatedSessionView } from '../session/hooks/use-session-actions/publish-created-view'

import { paneMirror } from './pane-mirror'
import { watchPreviewTiles } from './preview-tile'
import { PreviewTilePane } from './right-rail/preview'
import { type HoldableGuest, previewPageHeld, watchPreviewPageUse } from './right-rail/preview-page-hold'

vi.mock('./right-rail/preview-pane', () => ({
  PreviewPane: ({ tabId }: { tabId: string }) => createElement('div', { 'data-pane': tabId })
}))

const STORAGE_KEY = 'hermes.desktop.previewTabs.v2'
const url = (address: string) => ({ kind: 'url', label: 'Browser', source: address, url: address }) as const
const lastTab = () => $previewTabs.get().at(-1)!

/** The first message of the new chat on screen: its runtime and stored id arrive. */
const sendFirstMessage = (stored: string, profile: string, connectionId = 'local') => {
  setSessionOwnerHint(stored, { connectionId, profile })
  publishCreatedSessionView({
    capturedProfile: profile,
    capturedRoute: { connectionId, profile },
    created: { info: {}, session_id: stored } as never,
    navigate: vi.fn() as never,
    releaseCreatingSessionGuard: vi.fn(),
    runtimeStartedAt: 0,
    stored,
    updateSessionState: vi.fn() as never
  })
}

const showNewChat = (profile: string, connectionId = 'local') => {
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $newChatRoute.set({ connectionId, profile })
}

beforeEach(() => {
  watchPreviewDraftScope()
  $activeGatewayProfile.set('default')
  $newChatRoute.set(null)
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $newChatRoute.set(null)
  $connection.set(null)
  setPreviewScope('default')
  $previewTabs.set([])
  dropPreviewTabsForProfile('scout')
})

describe('a page opened in a new chat', () => {
  it('belongs to the agent the chat is for, and stays beside it on the first message', () => {
    // The window's gateway is still on the agent whose chat was open before.
    $activeGatewayProfile.set('scout')
    setSessionOwnerHint('scout-chat', { connectionId: 'local', profile: 'scout' })
    $selectedStoredSessionId.set('scout-chat')
    $activeSessionId.set('scout-chat')
    expect(getPreviewScope()).toBe('scout')
    showNewChat('default')
    newBrowserTab()
    const { id } = lastTab()

    expect(getPreviewScope()).toBe('default')
    expect(previewTabOwnerProfile(id)).toBe('default')

    sendFirstMessage('new-default-chat', 'default')
    expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([id])

    // The other agent's chat neither shows it nor may act on it.
    setPreviewScope('scout')
    expect(previewTabsFor({ profile: 'scout', runtimeId: 'scout-runtime', sessionId: 'scout-chat' })).toEqual([])
  })

  it('stays where the user put it in the layout on the first message', () => {
    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'w'
    })
    declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'grp-main' }))
    watchContributedPanes()
    watchPreviewTiles()
    showNewChat('default')
    newBrowserTab()
    const pane = `preview-tile:${lastTab().id}`
    moveTreePane(pane, { before: null, groupId: 'grp-main', pos: 'bottom' })
    const home = findGroupOfPane($layoutTree.get()!, pane)!.id

    sendFirstMessage('new-split-chat', 'default')

    expect(findGroupOfPane($layoutTree.get()!, pane)?.id).toBe(home)
  })
})

it('files a page opened while the app starts under the agent it starts for', async () => {
  vi.resetModules()
  vi.stubGlobal('hermesDesktop', { localProfile: 'scout' })
  const preview = await import('@/store/preview')
  const session = await import('@/store/session')
  const { $activeGatewayProfile: $gateway } = await import('@/store/profile')
  ;(await import('@/store/preview-draft-scope')).watchPreviewDraftScope()

  // No gateway has answered: its stores still name the default agent.
  expect($gateway.get()).toBe('default')
  preview.newBrowserTab()
  const { connectionId, id } = preview.$previewTabs.get().at(-1)!
  expect(connectionId).toBe('local')
  expect(preview.previewTabOwnerProfile(id)).toBe('scout')

  session.$connection.set({ connectionId: 'local', mode: 'local' } as never)
  $gateway.set('scout')
  session.$freshDraftReady.set(true)
  expect(preview.$visiblePreviewTabs.get().map(tab => tab.id)).toEqual([id])
  vi.unstubAllGlobals()
  vi.resetModules()
})

describe('a new chat for the same agent name on another machine', () => {
  // Box and this device both have a `default`; the gateway was on either before.
  const machines = ['local', 'box'] as const
  const other = { box: 'local', local: 'box' } as const

  it.each(machines)('neither shows, takes nor reads the page of a draft on %s', here => {
    const there = other[here]
    showNewChat('default', here)
    newBrowserTab()
    const { id } = lastTab()
    openPreview(url('https://draft.example/'))
    expect(lastTab()).toMatchObject({ connectionId: here, id })

    // By way of a second agent's chat, as a user switching around does.
    setSessionOwnerHint('scout-chat', { connectionId: here, profile: 'scout' })
    $selectedStoredSessionId.set('scout-chat')
    $activeSessionId.set('scout-chat')

    showNewChat('default', there)
    expect(getPreviewScope()).toBe('default')
    expect($visiblePreviewTabs.get()).toEqual([])
    expect(previewTabsFor(null)).toEqual([])

    sendFirstMessage(`${there}-chat`, 'default', there)
    const asker = { connectionId: there, profile: 'default', runtimeId: `${there}-chat`, sessionId: `${there}-chat` }
    expect($visiblePreviewTabs.get()).toEqual([])
    expect(previewTabsFor(asker)).toEqual([])
    // Before its stored id is known the asking runtime has only its machine.
    expect(previewTabsFor({ ...asker, sessionId: null })).toEqual([])
    expect(previewTabIdsVisibleTo(asker)).toEqual([])

    // Back in the first draft the page waits, and its own first message takes it.
    showNewChat('default', here)
    expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([id])
    sendFirstMessage(`${here}-chat`, 'default', here)
    expect(previewTabsFor(`${here}-chat`).map(tab => tab.id)).toEqual([id])
    expect(previewTabsFor(`${there}-chat`)).toEqual([])
  })
})

it("shows a remote chat the tab an older version stamped with this window's machine", () => {
  setSessionOwnerHint('box-chat', { connectionId: 'box', profile: 'default' })
  $selectedStoredSessionId.set('box-chat')
  $activeSessionId.set('box-runtime')
  $previewTabs.set([
    {
      connectionId: 'local',
      id: 'url:browser-old',
      pinned: false,
      sessionId: 'box-chat',
      target: url('https://kept.example/')
    }
  ])

  const asker = { connectionId: 'box', profile: 'default', runtimeId: 'box-runtime', sessionId: 'box-chat' }
  expect($visiblePreviewTabs.get()).toHaveLength(1)
  expect(previewTabsFor(asker)).toHaveLength(1)
  expect(previewTabIdsVisibleTo(asker)).toEqual(['url:browser-old'])
  // Its id names the chat, so no other chat gets it, on either machine.
  expect(previewTabsFor({ ...asker, runtimeId: 'other', sessionId: 'other' })).toEqual([])
})

it('gives a page to the chat it is unpinned in, on another machine too', () => {
  showNewChat('default', 'local')
  newBrowserTab()
  const { id } = lastTab()
  openPreview(url('https://pinned.example/'))
  setPreviewTabPinned(id, true)

  setSessionOwnerHint('box-chat', { connectionId: 'box', profile: 'default' })
  $selectedStoredSessionId.set('box-chat')
  $activeSessionId.set('box-runtime')
  setPreviewTabPinned(id, false)

  const asker = { connectionId: 'box', profile: 'default', runtimeId: 'box-runtime', sessionId: 'box-chat' }
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([id])
  expect(previewTabsFor(asker).map(tab => tab.id)).toEqual([id])
})

it('keeps the machine of an agent whose identity is resolved twice', () => {
  const asker = { connectionId: 'box', profile: 'default', runtimeId: 'box-runtime', sessionId: null }
  expect(ownerIdentity(ownerIdentity(asker)).connectionId).toBe('box')
})

describe('saving where a page went', () => {
  const saved = () => JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}') as Record<string, { id: string }[]>
  const row = (id: string, address: string) => ({
    connectionId: 'local',
    id,
    pinned: false,
    sessionId: id,
    target: url(address)
  })
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it('changes only its own entry among the tabs of other windows, and revives none', () => {
    openPreview(url('https://a.example/'))
    const mine = lastTab()
    const peer = row('url:browser-peer', 'https://b.example/')
    const other = row('url:browser-other', 'https://c.example/')
    // Another window has added its tabs since this one last wrote.
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ default: [peer, mine], scout: [other] }))

    noteBrowserPage(mine.id, { title: 'A2', url: 'https://a.example/2' })
    vi.advanceTimersByTime(1000)
    const moved = { ...mine, target: { ...mine.target, url: 'https://a.example/2' } }
    expect(saved()).toEqual({ default: [peer, JSON.parse(JSON.stringify(moved))], scout: [other] })

    // The pane going away saves its address the same way.
    commitBrowserTabLocation(mine.id, 'https://a.example/3')
    expect(saved().default.map(tab => tab.id)).toEqual([peer.id, mine.id])

    // The other window closed its tab, then this one's: neither comes back.
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ scout: [other] }))
    noteBrowserPage(mine.id, { title: 'A4', url: 'https://a.example/4' })
    vi.advanceTimersByTime(1000)
    commitBrowserTabLocation(mine.id, 'https://a.example/5')
    expect(saved()).toEqual({ scout: [other] })
  })

  it('never saves a page that is no place to come back to, nor a temporary forwarded port', () => {
    openPreview(url('https://docs.example/guide'))
    const { id } = lastTab()
    const address = () =>
      (saved().default as { id: string; target: { url: string } }[]).find(tab => tab.id === id)?.target.url

    const go = (to: string) => {
      noteBrowserPage(id, { title: 'T', url: to })
      vi.advanceTimersByTime(1000)
      const moved = address()
      // The whole list and the pane that goes away save the same address.
      newBrowserTab()
      expect(address()).toBe(moved)
      commitBrowserTabLocation(id, to)
      expect(address()).toBe(moved)

      return moved
    }

    for (const nowhere of [
      'about:blank',
      'chrome-error://chromewebdata/',
      'data:text/html,x',
      'blob:https://docs.example/1'
    ]) {
      expect(go(nowhere)).toBe('https://docs.example/guide')
    }

    rememberForward('http://localhost:5173/', 'http://127.0.0.1:45173/')
    expect(go('http://127.0.0.1:45173/form?step=2#name')).toBe('http://localhost:5173/form?step=2#name')
    expect(go('http://127.0.0.1:3000/mine')).toBe('http://127.0.0.1:3000/mine')
  })

  it('opens a saved remote address through a new forward, once the machine is connected', async () => {
    const reachPreviewUrl = vi.fn(async () => 'http://127.0.0.1:46001/form')
    vi.stubGlobal('hermesDesktop', { reachPreviewUrl })
    const guest = window.document.body.appendChild(window.document.createElement('div'))

    startGuestAt(guest, 'http://localhost:6006/form', 'box')
    expect(guest.getAttribute('src')).toBeNull()
    $connection.set({ connectionId: 'box', mode: 'remote' } as never)
    await vi.waitFor(() => expect(guest.getAttribute('src')).toBe('http://127.0.0.1:46001/form'))

    $connection.set(null)
    startGuestAt(guest, 'http://localhost:6007/', 'local')
    expect(guest.getAttribute('src')).toBe('http://localhost:6007/')
    guest.remove()
    vi.unstubAllGlobals()
  })

  it('leaves a tab blank when its first load is stopped while the forward opens', async () => {
    const forward = Promise.withResolvers<string>()
    vi.stubGlobal('hermesDesktop', { reachPreviewUrl: () => forward.promise })
    $connection.set({ connectionId: 'box', mode: 'remote' } as never)
    const guest = window.document.body.appendChild(window.document.createElement('div'))
    const stop = new AbortController()

    startGuestAt(guest, 'http://localhost:6010/', 'box', stop.signal)
    stop.abort()
    forward.resolve('http://127.0.0.1:46010/')
    await forward.promise
    await Promise.resolve()

    // Blank, not without an address: a guest that has none never attaches, and could not be sent on.
    expect(guest.getAttribute('src')).toBe('about:blank')
    $connection.set(null)
    guest.remove()
    vi.unstubAllGlobals()
  })

  it("pops out a page another window dropped from the saved list, and keeps that window's tabs", async () => {
    const openBrowserWindow = vi.fn(async () => ({ ok: true }))
    vi.stubGlobal('hermesDesktop', { openBrowserWindow })
    rememberForward('http://localhost:7007/', 'http://127.0.0.1:47007/')
    openPreview(url('http://127.0.0.1:47007/start'))
    const { id } = lastTab()
    const peer = row('url:browser-peer', 'https://b.example/')
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ default: [peer] }))
    noteBrowserPage(id, { title: 'Next', url: 'http://127.0.0.1:47007/next' })
    vi.advanceTimersByTime(1000)
    expect(saved().default.map(tab => tab.id)).toEqual([peer.id])

    popOutBrowserTab(id)
    expect(openBrowserWindow).toHaveBeenCalledWith(id)
    expect(saved().default.map(tab => tab.id)).toEqual([peer.id, id])

    // The pop-out is a renderer of its own: only storage reaches it.
    vi.resetModules()
    window.sessionStorage.clear()
    window.history.replaceState(null, '', '?win=browser')
    const popped = await import('@/store/preview')
    const { forwardedPageUrl } = await import('@/lib/preview-origin')
    const target = popped.$previewTabs.get().find(tab => tab.id === id)?.target
    expect(target?.url).toBe('http://localhost:7007/next')
    expect(forwardedPageUrl(target!.url)).toBe('http://127.0.0.1:47007/next')

    // Reloading that window finds the same page, with no connection to ask.
    vi.resetModules()
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ default: saved().default.map(tab => ({ ...tab, forward: undefined })) })
    )
    await import('@/store/preview')
    expect((await import('@/lib/preview-origin')).forwardedPageUrl(target!.url)).toBe('http://127.0.0.1:47007/next')
    window.history.replaceState(null, '', window.location.pathname)
    vi.unstubAllGlobals()
  })

  it('writes once for many moves, within a second, and at once when the window goes', () => {
    openPreview(url('https://a.example/'))
    const { id } = lastTab()
    const write = vi.spyOn(Storage.prototype, 'setItem')
    const writes = () => write.mock.calls.filter(([key]) => key === STORAGE_KEY).length

    for (let step = 0; step < 50; step++) {
      noteBrowserPage(id, { title: 'A', url: `https://a.example/${step}` })
      vi.advanceTimersByTime(20)
    }

    expect(writes()).toBeLessThanOrEqual(2)
    expect(JSON.stringify(saved())).toContain('https://a.example/49')

    noteBrowserPage(id, { title: 'A', url: 'https://a.example/last' })
    window.dispatchEvent(new Event('pagehide'))
    expect(JSON.stringify(saved())).toContain('https://a.example/last')
    write.mockRestore()
  })
})

it('saves the address a Browser shows while it is open, and a new target over it', () => {
  openPreview(url('about:blank'))
  const { id } = lastTab()
  const saved = () => localStorage.getItem(STORAGE_KEY) ?? ''

  noteBrowserPage(id, { title: 'Form', url: 'https://typed.example/form' })
  window.dispatchEvent(new Event('pagehide'))
  expect(saved()).toContain('https://typed.example/form')
  // The live target is untouched: the pane would steer the page back to it.
  expect(lastTab().target.url).toBe('about:blank')

  openPreview(url('https://agent.example/'))
  expect(saved()).toContain('https://agent.example/')
  expect(saved()).not.toContain('https://typed.example/form')
})

it("ends a deleted agent's hidden page", () => {
  setPreviewScope('scout')
  openPreview(url('https://scout.example/'))
  const { id } = lastTab()
  setPreviewScope('default')
  const { container } = render(createElement(PreviewTilePane, { tabId: id }))
  expect(container.querySelector('[data-pane]')).not.toBeNull()

  act(() => dropPreviewTabsForProfile('scout'))
  expect(container.querySelector('[data-pane]')).toBeNull()
})

describe('the hidden-page limit', () => {
  it('passes over tiles in use, then lets the oldest go at the held limit', async () => {
    const { atom } = await import('nanostores')
    const $shown = atom<{ id: string }[]>([])
    const inUse = new Set(['a', 'c', 'd', 'e'])

    paneMirror({
      close: () => undefined,
      held: async key => inUse.has(key),
      heldLimit: 3,
      key: tile => tile.id,
      minWidth: '1rem',
      prefix: 'stays-probe',
      render: () => null,
      retain: () => true,
      retainLimit: 2,
      source: $shown,
      title: key => key
    })()

    const kept = () =>
      registry.getArea('panes').flatMap(pane => (pane.id.startsWith('stays-probe:') ? [pane.id.slice(12)] : []))

    const visit = async (id: string) => {
      $shown.set([{ id }])
      await vi.waitFor(() => undefined)
    }

    for (const id of ['a', 'b', 'c', 'd']) {
      await visit(id)
    }

    expect(kept()).toEqual(['a', 'c', 'd'])

    await visit('e')
    await visit('f')
    expect(kept()).toEqual(['c', 'd', 'e', 'f'])
  })

  it('lets a newer check cancel one that is still waiting', async () => {
    const { atom } = await import('nanostores')
    const $shown = atom<{ id: string }[]>([])
    const answers: ((held: boolean) => void)[] = []
    let typed = false

    paneMirror({
      close: () => undefined,
      // `a` is a form, `b` is slow to answer, the others are in use.
      held: key => (key === 'a' ? typed : key === 'b' ? new Promise(resolve => answers.push(resolve)) : true),
      heldLimit: 9,
      key: tile => tile.id,
      minWidth: '1rem',
      prefix: 'stays-stale',
      render: () => null,
      retain: () => true,
      retainLimit: 2,
      source: $shown,
      title: key => key
    })()

    const kept = () => registry.getArea('panes').some(pane => pane.id === 'stays-stale:a')
    ;['a', 'b', 'c', 'd'].forEach(id => $shown.set([{ id }]))
    // Back to the form while `b` is still thinking, type, and away again.
    $shown.set([{ id: 'a' }])
    typed = true
    $shown.set([{ id: 'd' }])

    answers[0]!(true)
    answers.forEach(answer => answer(true))
    await new Promise(resolve => setTimeout(resolve))
    expect(kept()).toBe(true)
  })

  it('counts a page that has not answered yet as in use', async () => {
    vi.useFakeTimers()
    const guest = window.document.createElement('div') as HoldableGuest
    guest.executeJavaScript = () => new Promise(resolve => setTimeout(resolve, 2_100, true))
    const stop = watchPreviewPageUse(guest, 'slow')
    const held = previewPageHeld('slow')
    await vi.advanceTimersByTimeAsync(2_000)
    expect(await held).toBe(true)
    stop()
    vi.useRealTimers()
  })

  it('asks the page itself, and never waits for one that is gone', async () => {
    const guest = window.document.createElement('div') as HoldableGuest
    guest.executeJavaScript = async code => window.eval(code)
    const stop = watchPreviewPageUse(guest, 'tab')
    guest.dispatchEvent(new Event('dom-ready'))
    const field = window.document.body.appendChild(window.document.createElement('input'))

    expect(await previewPageHeld('tab')).toBe(false)

    // Set by the page, not typed: nothing of the user's is in it.
    field.value = 'prefilled'
    field.dispatchEvent(new Event('input', { bubbles: true }))
    expect(await previewPageHeld('tab')).toBe(false)

    guest.isCurrentlyAudible = () => true
    expect(await previewPageHeld('tab')).toBe(true)

    guest.isCurrentlyAudible = () => {
      throw new Error('detached')
    }

    expect(await previewPageHeld('tab')).toBe(false)
    stop()
    field.remove()
    expect(previewPageHeld('tab')).toBe(false)
  })
})
