// @vitest-environment jsdom
// The real tab renderer (PaneTab + TreeGroup), not the lead on its own: an idle
// chat must not pay for a missing mark, and a live one must SAY its state.
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { TreeGroup } from '@/components/pane-shell/tree/renderer/tree-group'
import { registry } from '@/contrib/registry'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $unreadFinishedSessionIds } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { PortalChatTabMark, PortalChatTabStatus } from './sidebar/portal/portal-live-mark'

const SESSION = 'stored-chat'

let root: null | Root = null
let container: HTMLDivElement | null = null
let disposePane: (() => void) | null = null

function mountChatTab(): HTMLElement {
  disposePane = registry.register({
    area: 'panes',
    data: {
      placement: 'main',
      tabDescription: () => <PortalChatTabStatus storedSessionId={SESSION} />,
      tabLead: () => <PortalChatTabMark storedSessionId={SESSION} />
    },
    id: 'chat',
    render: () => <div>Chat</div>,
    title: 'Chat'
  })

  container = globalThis.document.createElement('div')
  globalThis.document.body.append(container)
  root = createRoot(container)
  act(() => {
    root!.render(
      <MemoryRouter>
        <TreeGroup node={group(['chat'], { id: 'chat-zone', tabStrip: 'always' })} />
      </MemoryRouter>
    )
  })

  return container.querySelector<HTMLElement>('[data-tree-tab="chat"]')!
}

/** The wrapper that carries the lead's spacing — its margins must vanish when
 *  the lead renders nothing (an idle chat). */
function leadSpacer(tab: HTMLElement): HTMLElement {
  return tab.querySelector<HTMLElement>('.tab-key-hint-icon > span')!
}

function tabDescription(tab: HTMLElement): string {
  const id = tab.getAttribute('aria-describedby')

  return id ? (globalThis.document.getElementById(id)?.textContent ?? '') : ''
}

beforeEach(() => {
  clearAllSessionStates()
  $unreadFinishedSessionIds.set([])
  vi.stubGlobal('CSS', { escape: (value: string) => value })
  stubResizeObserver()
  stubMenuDomApis()
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(
    () => ({ bottom: 768, height: 768, left: 0, right: 1024, top: 0, width: 1024, x: 0, y: 0 }) as DOMRect
  )
})

afterEach(() => {
  if (root) {
    act(() => root!.unmount())
  }

  container?.remove()
  disposePane?.()
  root = null
  container = null
  disposePane = null
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  clearAllSessionStates()
  $unreadFinishedSessionIds.set([])
})

describe('a Portal chat tab’s live status', () => {
  it('keeps an idle tab tight and silent', () => {
    const tab = mountChatTab()
    const spacer = leadSpacer(tab)

    // An empty lead renders no node, so the wrapper collapses instead of
    // widening the tab by its margins (`empty:hidden`).
    expect(spacer.childNodes).toHaveLength(0)
    expect(spacer.className).toContain('empty:hidden')
    expect(tab.querySelector('.portal-row-mark')).toBeNull()
    // The description node exists but is empty: the tab keeps its title alone.
    expect(tabDescription(tab)).toBe('')
  })

  it('announces a working chat from the tab itself', () => {
    const tab = mountChatTab()

    act(() => publishSessionState('runtime-chat', { ...createClientSessionState(SESSION), busy: true }))

    expect(tab.querySelector<HTMLElement>('.portal-row-mark')?.dataset.state).toBe('working')
    expect(leadSpacer(tab).childNodes.length).toBeGreaterThan(0)
    expect(tabDescription(tab)).toBe('Session running')
  })

  it('announces a chat waiting on the user', () => {
    const tab = mountChatTab()

    act(() =>
      publishSessionState('runtime-chat', {
        ...createClientSessionState(SESSION),
        busy: true,
        needsInput: true
      })
    )

    expect(tab.querySelector<HTMLElement>('.portal-row-mark')?.dataset.state).toBe('needs-input')
    expect(tabDescription(tab)).toBe('Needs your input')
  })

  it('announces a chat whose turn finished unread', () => {
    const tab = mountChatTab()

    act(() => $unreadFinishedSessionIds.set([SESSION]))

    expect(tab.querySelector<HTMLElement>('.portal-row-mark')?.dataset.state).toBe('unread')
    expect(tabDescription(tab)).toBe('Finished — unread')
  })

  it('clears the spoken status when the tab settles back to idle', () => {
    const tab = mountChatTab()

    act(() => publishSessionState('runtime-chat', { ...createClientSessionState(SESSION), busy: true }))
    expect(tabDescription(tab)).toBe('Session running')

    act(() => clearAllSessionStates())

    expect(tab.querySelector('.portal-row-mark')).toBeNull()
    expect(leadSpacer(tab).childNodes).toHaveLength(0)
    expect(tabDescription(tab)).toBe('')
  })
})
