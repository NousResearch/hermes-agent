import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DEFAULT_TREE, DEMO_TREE } from '@/app/contrib/layout-presets'
import { SimplifiedNavigationSurface } from '@/app/contrib/simplified-navigation-surface'
import { allPaneIds, findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $activePresetId,
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  applyTree,
  bindTreeSideVisibility,
  isPaneVisible,
  noteActiveTreeGroup,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { $fileBrowserOpen } from '@/store/layout'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $previewTabs } from '@/store/preview'
import { $rotatedSessionIds } from '@/store/preview-ownership'
import { $reviewOpen } from '@/store/review'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { $terminalTakeover } from '../right-sidebar/store'

import { $chatToolPanels, adoptDraftToolPanel, bindChatToolPanels, bindChatToolRouteCollapse } from './chat-tool-panel'

const tools = { files: $fileBrowserOpen, review: $reviewOpen, terminal: $terminalTakeover }

const openTools = () =>
  Object.entries(tools)
    .filter(([, store]) => store.get())
    .map(([name]) => name)

let stops: (() => void)[] = []

function reset() {
  stops.forEach(stop => stop())
  stops = []
  act(() => {
    $selectedStoredSessionId.set(null)
    Object.values(tools).forEach(store => store.set(false))
    $chatToolPanels.set({})
    $rotatedSessionIds.set(new Map())
    $routeCollapsedPanes.set(new Set())
    $hiddenTreePanes.set(new Set())
    $collapsedTreeSides.set(new Set())
    $dismissedPanes.set(new Set())
    $previewTabs.set([])
    $narrowViewport.set(false)
    $activePresetId.set('default')
    $layoutTree.set(null)
    noteActiveTreeGroup(null)
  })
}

beforeEach(() => {
  reset()
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  reset()
  $shellChoice.set(null)
})

const focus = (chat: null | string) => act(() => $selectedStoredSessionId.set(chat))

// Boot (or a profile switch) lands on a new chat with nothing open: that must not become the new chat's
// own layout, or the first New Chat after opening a chat with tools closes the panel again.
it('starts the first new chat after booting on a new chat from the last layout', () => {
  focus(null)
  stops.push(bindChatToolPanels())
  focus('chat-a')
  act(() => $fileBrowserOpen.set(true))

  focus(null)
  expect(openTools()).toEqual(['files'])
})

describe('each chat keeps its own tool panel (redesign)', () => {
  beforeEach(() => {
    focus('chat-a')
    stops.push(bindChatToolPanels())
  })

  it('comes back to the tools a chat had open, and a chat it never showed starts with the last layout', () => {
    act(() => $fileBrowserOpen.set(true))
    focus('chat-b')
    expect(openTools()).toEqual(['files'])

    act(() => $terminalTakeover.set(true))
    focus('chat-a')
    expect(openTools()).toEqual(['files'])

    act(() => $fileBrowserOpen.set(false))
    focus('chat-b')
    expect(openTools()).toEqual(['files', 'terminal'])
    focus('chat-a')
    expect(openTools()).toEqual([])
  })

  // Closing Files folds the panel's side, as in the app (bindLayoutSides).
  const PAGE = 'preview-tile:url:web'
  const inPanel = group([OVERVIEW_PANE_ID, 'files', PAGE, 'notes:pane'])
  const belowPanel = split('column', [group([OVERVIEW_PANE_ID, 'files', 'notes:pane']), group([PAGE])])

  it.each([
    { column: inPanel, notesHidden: false, pageShown: true, pinned: true, where: 'pinned in the panel' },
    { column: belowPanel, notesHidden: true, pageShown: true, pinned: true, where: 'pinned below the panel' },
    {
      column: inPanel,
      notesHidden: false,
      outer: true,
      pageShown: true,
      pinned: true,
      where: 'pinned, another to its right'
    },
    { column: inPanel, notesHidden: true, pageShown: false, pinned: false, where: 'not pinned' }
  ])(
    'switching from Files to a chat with no tools open, Browser page $where',
    async ({ column, notesHidden, outer, pageShown, pinned }) => {
      const target = { kind: 'url', label: 'Web', source: 'https://a.test', url: 'https://a.test' } as const
      // Registered as the app registers a Browser tab (pane-mirror.ts).
      for (const id of [PAGE, 'preview-tile:url:outer']) {
        stops.push(registry.register({ area: 'panes', data: { placement: 'main' }, id, render: () => null }))
      }

      stops.push(
        registry.register({ area: 'panes', data: { placement: 'right' }, id: 'closed:pane', render: () => null })
      )
      act(() => {
        bindTreeSideVisibility('right', $fileBrowserOpen, open => $fileBrowserOpen.set(open))
        $previewTabs.set([{ id: 'url:web', pinned, target }])
        $layoutTree.set(
          split('row', [
            group(['sessions']),
            group(['workspace']),
            column,
            ...(outer ? [group(['preview-tile:url:outer'])] : [])
          ])
        )
        $fileBrowserOpen.set(true)
        revealTreePane(PAGE)
        $dismissedPanes.set(new Set(['closed:pane']))
      })
      expect(isPaneVisible(PAGE)).toBe(true)
      $chatToolPanels.set({ ...$chatToolPanels.get(), 'chat-b': [] })
      focus('chat-b')
      await Promise.resolve()

      expect($fileBrowserOpen.get()).toBe(false)
      expect(isPaneVisible(PAGE)).toBe(pageShown)
      expect($hiddenTreePanes.get().has('notes:pane')).toBe(notesHidden)
      expect($dismissedPanes.get().has('closed:pane')).toBe(true)
    }
  )

  it('keeps a borrowed layout with the chat, whatever another chat shows next', () => {
    act(() => $fileBrowserOpen.set(true))
    focus('chat-b')
    focus('chat-a')
    act(() => {
      $fileBrowserOpen.set(false)
      $reviewOpen.set(true)
    })
    focus('chat-b')
    expect(openTools()).toEqual(['files'])
  })

  it('makes a visited chat the newest entry, so the bound drops the least recently visited', () => {
    act(() => $fileBrowserOpen.set(true))
    focus('chat-b')
    focus('chat-c')
    focus('chat-a')
    expect(Object.keys($chatToolPanels.get())).toEqual(['chat-b', 'chat-c', 'chat-a'])
  })

  it('keeps a chat the user closed everything in closed', () => {
    act(() => $fileBrowserOpen.set(true))
    focus('chat-b')
    act(() => $fileBrowserOpen.set(false))
    focus('chat-a')
    expect(openTools()).toEqual(['files'])
    focus('chat-b')
    expect(openTools()).toEqual([])
    expect($chatToolPanels.get()['chat-b']).toEqual([])
  })

  it('remembers across a reload through the persisted map', () => {
    act(() => {
      $reviewOpen.set(true)
      $terminalTakeover.set(true)
    })
    focus('chat-b')
    act(() => $terminalTakeover.set(false))
    expect($chatToolPanels.get()).toEqual({ 'chat-a': ['review', 'terminal'], 'chat-b': ['review'] })
  })

  it('reads an empty saved entry back after a reload as a chat with its panel closed', async () => {
    const key = 'hermes.desktop.chatToolPanels.v1'
    localStorage.setItem(key, JSON.stringify({ 'chat-b': [], 'chat-c': ['files', 'nope'] }))

    try {
      vi.resetModules()
      const reloaded = await import('./chat-tool-panel')
      expect(reloaded.$chatToolPanels.get()).toEqual({ 'chat-b': [], 'chat-c': ['files'] })
    } finally {
      localStorage.removeItem(key)
      vi.resetModules()
    }
  })

  it('starts the next new chat from the last layout when the user left the last one untouched', () => {
    act(() => $fileBrowserOpen.set(true))
    focus(null)
    expect(openTools()).toEqual(['files'])

    focus('chat-b')
    act(() => {
      $fileBrowserOpen.set(false)
      $terminalTakeover.set(true)
    })
    focus(null)
    expect(openTools()).toEqual(['terminal'])
  })

  it('hands a new chat its panel on its first send, and the next new chat starts with the last layout', () => {
    focus(null)
    expect(openTools()).toEqual([])
    act(() => $terminalTakeover.set(true))
    adoptDraftToolPanel('chat-new')
    focus('chat-new')
    expect(openTools()).toEqual(['terminal'])
    act(() => $reviewOpen.set(true))
    focus(null)
    expect(openTools()).toEqual(['review', 'terminal'])
  })

  it('keeps the panel through a compression rotation of the same conversation', () => {
    act(() => $fileBrowserOpen.set(true))
    act(() => $rotatedSessionIds.set(new Map([['chat-a', 'chat-a2']])))
    focus('chat-a2')
    expect(openTools()).toEqual(['files'])
    expect($chatToolPanels.get()).toEqual({ 'chat-a2': ['files'] })
  })

  it('leaves classic with one panel for the whole window', () => {
    act(() => $shellChoice.set(false))
    act(() => $fileBrowserOpen.set(true))
    focus('chat-b')
    expect(openTools()).toEqual(['files'])
  })

  it('keeps the shared tool panel steady when switching focus between side-by-side split chat panes', () => {
    // Left pane shows primary chat (chat-a, Terminal open); right pane shows split chat-b (no tools).
    act(() => {
      $layoutTree.set(
        split('row', [
          group(['workspace'], { id: 'grp-left' }),
          group(['session-tile:chat-b'], { id: 'grp-right' }),
          group(['terminal'], { id: 'grp-tools' })
        ])
      )
      noteActiveTreeGroup('grp-left')
      $terminalTakeover.set(true)
    })
    expect(openTools()).toEqual(['terminal'])

    // Hovering or clicking back and forth across the split divider must never close/re-open Terminal.
    for (let i = 0; i < 6; i += 1) {
      act(() => noteActiveTreeGroup(i % 2 === 0 ? 'grp-right' : 'grp-left'))
      expect(openTools()).toEqual(['terminal'])
    }

    // Explicit manual close while focused on chat-b still works and records for chat-b without clobbering chat-a.
    act(() => noteActiveTreeGroup('grp-right'))
    act(() => $terminalTakeover.set(false))
    expect(openTools()).toEqual([])
    expect($chatToolPanels.get()['chat-a']).toEqual(['terminal'])

    // Once the split closes back to a single visible chat pane, per-chat restoration resumes cleanly.
    act(() => {
      $layoutTree.set(
        split('row', [group(['workspace'], { id: 'grp-left' }), group(['terminal'], { id: 'grp-tools' })])
      )
      noteActiveTreeGroup('grp-left')
    })
    focus('chat-b')
    expect(openTools()).toEqual([])
    focus('chat-a')
    expect(openTools()).toEqual(['terminal'])
  })

  it('heals tools trapped in the left sessions group when binding in Portal, leaving Classic untouched', () => {
    reset()
    $shellChoice.set(true)
    act(() => {
      $layoutTree.set(
        split('row', [
          group(['sessions', 'portal-overview', 'files'], { active: 'portal-overview', id: 'grp-sessions' }),
          group(['workspace'], { active: 'workspace', id: 'grp-main' })
        ])
      )
    })
    focus('chat-a')
    stops.push(bindChatToolPanels())

    const portalTree = $layoutTree.get()!
    expect(findGroupOfPane(portalTree, 'sessions')?.panes).toEqual(['sessions'])
    expect(portalTree.type).toBe('split')
    const row = portalTree as Extract<typeof portalTree, { type: 'split' }>
    const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))
    const overviewIndex = row.children.findIndex(child => allPaneIds(child).includes('portal-overview'))
    expect(overviewIndex).toBeGreaterThan(mainIndex)

    reset()
    $shellChoice.set(false)
    const classicQuad = split('row', [
      group(['sessions', 'files'], { active: 'sessions', id: 'grp-sessions' }),
      group(['workspace'], { active: 'workspace', id: 'grp-main' })
    ])
    act(() => $layoutTree.set(classicQuad))
    focus('chat-a')
    stops.push(bindChatToolPanels())

    expect(findGroupOfPane($layoutTree.get()!, 'sessions')?.panes).toEqual(['sessions', 'files'])
  })

  it('retries sessions tool evacuation when a narrow Portal window widens, while leaving Classic untouched', () => {
    reset()
    $shellChoice.set(true)
    act(() => {
      $narrowViewport.set(true)
      $layoutTree.set(
        split('row', [
          group(['sessions', 'portal-overview', 'files'], { active: 'sessions', id: 'grp-sessions' }),
          group(['workspace'], { active: 'workspace', id: 'grp-main' })
        ])
      )
    })
    focus('chat-a')
    stops.push(bindChatToolPanels())

    // Narrow boot skips docked-panel repair.
    expect(findGroupOfPane($layoutTree.get()!, 'sessions')?.panes).toEqual(['sessions', 'portal-overview', 'files'])

    // Widening the viewport retries the repair without requiring a chat switch or toggle.
    act(() => $narrowViewport.set(false))

    const portalTree = $layoutTree.get()!
    expect(findGroupOfPane(portalTree, 'sessions')?.panes).toEqual(['sessions'])
    expect(portalTree.type).toBe('split')
    const row = portalTree as Extract<typeof portalTree, { type: 'split' }>
    const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))
    const overviewIndex = row.children.findIndex(child => allPaneIds(child).includes('portal-overview'))
    expect(overviewIndex).toBeGreaterThan(mainIndex)

    // Classic stays untouched across narrow -> wide transitions.
    reset()
    $shellChoice.set(false)
    act(() => {
      $narrowViewport.set(true)
      $layoutTree.set(
        split('row', [
          group(['sessions', 'files'], { active: 'sessions', id: 'grp-sessions' }),
          group(['workspace'], { active: 'workspace', id: 'grp-main' })
        ])
      )
    })
    focus('chat-a')
    stops.push(bindChatToolPanels())
    act(() => $narrowViewport.set(false))

    expect(findGroupOfPane($layoutTree.get()!, 'sessions')?.panes).toEqual(['sessions', 'files'])
  })

  it('evacuates tools trapped in sessions when switching to a chat with no entry of its own', () => {
    act(() => {
      $layoutTree.set(
        split('row', [
          group(['sessions', 'files'], { active: 'sessions', id: 'grp-sessions' }),
          group(['workspace'], { active: 'workspace', id: 'grp-main' })
        ])
      )
      $fileBrowserOpen.set(true)
    })

    focus('chat-unvisited')

    const tree = $layoutTree.get()!
    expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
    expect(openTools()).toEqual(['files'])
    expect(tree.type).toBe('split')
    const row = tree as Extract<typeof tree, { type: 'split' }>
    const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))
    const filesIndex = row.children.findIndex(child => allPaneIds(child).includes('files'))
    expect(filesIndex).toBeGreaterThan(mainIndex)
  })

  it('skips automatic evacuation while the borrowed onboarding demo layout is active', () => {
    act(() => {
      $layoutTree.set(DEFAULT_TREE)
      applyTree(DEMO_TREE, 'demo')
    })

    // Focusing an onboarding chat in wide Portal must keep DEMO_TREE as one solo group.
    focus('chat-onboarding')

    const tree = $layoutTree.get()!
    expect(tree.type).toBe('group')

    if (tree.type === 'group') {
      expect(tree.tabStrip).toBe('never')
      expect(tree.active).toBe('workspace')
    }
  })
})

function Surface() {
  const navigate = useNavigate()

  return <SimplifiedNavigationSurface onNavigate={item => item.route && navigate(item.route)} />
}

function mount(route: string) {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <RootTooltipProvider>
        <Surface />
      </RootTooltipProvider>
    </MemoryRouter>
  )
}

const chatWithTools = (extra: string[] = []) =>
  split('row', [group(['sessions']), group(['workspace']), group(['files', 'terminal', 'preview-tile:web', ...extra])])

describe('no page shows the chat tool panel (redesign)', () => {
  beforeEach(() => {
    stops.push(bindChatToolRouteCollapse())
    act(() => $layoutTree.set(chatWithTools()))
  })

  it('takes the tools off screen on a page without closing or unmounting them, and brings them back on the chat', () => {
    act(() => $fileBrowserOpen.set(true))
    mount('/')
    expect([...$routeCollapsedPanes.get()].filter(id => id !== 'sessions')).toEqual([])

    fireEvent.click(screen.getByRole('button', { name: 'Hermes Market' }))
    expect($routeCollapsedPanes.get()).toEqual(new Set(['sessions', 'files', 'terminal', 'preview-tile:web']))
    // Not the user's hide: nothing is unmounted and the chat's choice stands.
    expect($hiddenTreePanes.get().size).toBe(0)
    expect($fileBrowserOpen.get()).toBe(true)

    // A tool that joins while the page is up (an agent's Browser tab) stays off screen too.
    act(() => $layoutTree.set(chatWithTools(['preview-tile:late'])))
    expect($routeCollapsedPanes.get().has('preview-tile:late')).toBe(true)

    fireEvent.click(screen.getByRole('button', { name: 'Chats' }))
    expect($routeCollapsedPanes.get()).toEqual(new Set())
  })

  it('leaves classic pages alone', () => {
    $shellChoice.set(false)
    mount('/capabilities')
    expect($routeCollapsedPanes.get()).toEqual(new Set())
  })
})
