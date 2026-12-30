import '@/store/session-states'

import { act, cleanup, render } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { findGroupOfPane, group } from '@/components/pane-shell/tree/model'
import { $layoutTree, declareDefaultTree, moveTreePane, watchContributedPanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { noteBrowserPage } from '@/store/browser-pages'
import {
  $previewTabs,
  $visiblePreviewTabs,
  dropPreviewTabsForProfile,
  getPreviewScope,
  newBrowserTab,
  openPreview,
  previewTabOwnerProfile,
  previewTabsFor,
  setPreviewScope
} from '@/store/preview'
import { $activeGatewayProfile, $newChatRoute } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, setSessionOwnerHint } from '@/store/session'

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
const sendFirstMessage = (stored: string, profile: string) => {
  setSessionOwnerHint(stored, { connectionId: 'local', profile })
  publishCreatedSessionView({
    capturedProfile: profile,
    capturedRoute: { connectionId: 'local', profile },
    created: { info: {}, session_id: stored } as never,
    navigate: vi.fn() as never,
    releaseCreatingSessionGuard: vi.fn(),
    runtimeStartedAt: 0,
    stored,
    updateSessionState: vi.fn() as never
  })
}

const showNewChat = (profile: string) => {
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $newChatRoute.set({ connectionId: 'local', profile })
}

beforeEach(() => {
  $activeGatewayProfile.set('default')
  $newChatRoute.set(null)
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $newChatRoute.set(null)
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
    registry.register({ area: 'panes', data: { placement: 'main', uncloseable: true }, id: 'workspace', render: () => null, title: 'w' })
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

it('saves the address a Browser shows while it is open, and a new target over it', () => {
  openPreview(url('about:blank'))
  const { id } = lastTab()
  const saved = () => localStorage.getItem(STORAGE_KEY) ?? ''

  noteBrowserPage(id, { title: 'Form', url: 'https://typed.example/form' })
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
