// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { useCwdActions } from '@/app/session/hooks/use-cwd-actions'
import { createNewSessionTile } from '@/app/session/hooks/use-session-actions/pending-project-create'
import type { ClientSessionState } from '@/app/types'
import * as model from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { clearSessionDraft, freshDraftScope, onComposerDraftSyncRequest, stashSessionDraft } from '@/store/composer'
import { noteDraftTabFolder } from '@/store/fresh-draft-cwd'
import { $projectTree } from '@/store/project-tree'
import * as session from '@/store/session'
import * as states from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { $workspaceIsPage } from '../routes'

import { frontUntouchedDraftTab } from './reuse-draft-tab'

beforeAll(() => {
  const disposeWorkspace = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })

  tree.watchContributedPanes()
  paneMirror({
    source: states.$sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    dir: () => 'center',
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: states.closeSessionTile
  })()

  return disposeWorkspace
})

const TILE_IDS = ['draft-a', 'used-b', 'bot-c', 'home-d', 'proj-e']

function idleState(messages = 0, cwd = ''): ClientSessionState {
  return {
    busy: false,
    cwd,
    messages: Array.from({ length: messages }, (_, i) => ({ id: `m${i}` }))
  } as ClientSessionState
}

function openTile(
  id: string,
  runtimeId: string,
  messages = 0,
  workspaceMode: 'bots' | 'sessions' = 'sessions',
  cwd = ''
) {
  states.openSessionTile(id, 'center', 'workspace', undefined, { workspaceMode })
  states.patchSessionTile(id, { runtimeId })
  states.$sessionStates.set({ ...states.$sessionStates.get(), [runtimeId]: idleState(messages, cwd) })
  // The create path fronts what it opened; the user is now looking at this tab.
  states.focusOpenSession(id, { workspaceMode })
}

const activePane = () => model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active

function reset() {
  TILE_IDS.forEach(id => states.discardSessionTile(id))
  TILE_IDS.forEach(id => clearSessionDraft(id))
  states.$sessionStates.set({})
  tree.$layoutTree.set(null)
  tree.$activeTreeGroup.set(null)
  session.$selectedStoredSessionId.set(null)
  session.$activeSessionId.set(null)
  session.setSessions([])
  session.setNewChatWorkspaceTarget(undefined)
  session.setCurrentCwd('')
  session.$connection.set(null)
  session.applyConfiguredDefaultProjectDir(null)
  $projectTree.set([])
  clearSessionDraft(freshDraftScope())
  $workspaceIsPage.set(false)
  window.localStorage.clear()
}

describe('the tab-strip "+" reuses an untouched New session draft (#145594)', () => {
  beforeEach(() => {
    reset()
    tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'main' }))
  })

  afterEach(reset)

  it('fronts the blank draft tab instead of asking for another one', () => {
    session.$selectedStoredSessionId.set('loaded-chat')
    openTile('draft-a', 'rt-a')
    openTile('used-b', 'rt-b', 2)
    expect(activePane()).toBe('session-tile:used-b')

    expect(frontUntouchedDraftTab()).toBe(true)
    expect(activePane()).toBe('session-tile:draft-a')
    expect(states.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['draft-a', 'used-b'])
  })

  it('fronts main when main is the blank new chat', () => {
    openTile('used-b', 'rt-b', 2)
    expect(activePane()).toBe('session-tile:used-b')

    expect(frontUntouchedDraftTab()).toBe(true)
    expect(activePane()).toBe('workspace')
  })

  it('still opens a new tab once every draft has been used', () => {
    session.$selectedStoredSessionId.set('loaded-chat')
    openTile('draft-a', 'rt-a')
    stashSessionDraft('draft-a', 'half-typed question', [])
    openTile('used-b', 'rt-b', 1)
    openTile('bot-c', 'rt-c', 0, 'bots')

    expect(frontUntouchedDraftTab()).toBe(false)

    clearSessionDraft('draft-a')
    session.setSessions([{ id: 'draft-a' } as SessionInfo])
    expect(frontUntouchedDraftTab()).toBe(false)
  })

  it('counts text still in the editor, not yet stashed by the debounce', () => {
    session.$selectedStoredSessionId.set('loaded-chat')
    openTile('draft-a', 'rt-a')
    openTile('used-b', 'rt-b', 1)

    const stop = onComposerDraftSyncRequest(({ mode, target }) => {
      if (mode === 'flush' && target === 'tile:draft-a') {
        stashSessionDraft('draft-a', 'just typed', [])
      }
    })

    try {
      expect(frontUntouchedDraftTab()).toBe(false)
    } finally {
      stop()
    }
  })

  it('does not treat a typed main draft or a page as blank', () => {
    stashSessionDraft(freshDraftScope(), 'draft text', [])
    expect(frontUntouchedDraftTab()).toBe(false)

    clearSessionDraft(freshDraftScope())
    $workspaceIsPage.set(true)
    expect(frontUntouchedDraftTab()).toBe(false)
  })

  it('does not reuse a tab whose session state is not known yet', () => {
    session.$selectedStoredSessionId.set('loaded-chat')
    states.openSessionTile('draft-a', 'center', 'workspace', undefined, { workspaceMode: 'sessions' })

    expect(frontUntouchedDraftTab()).toBe(false)
  })
})

describe('the tab-strip "+" starts in Home, not in a blank project draft', () => {
  const ATLAS = '/work/atlas'

  beforeEach(() => {
    reset()
    tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'main' }))
    $projectTree.set([{ id: 'p_atlas', label: 'Atlas', path: ATLAS, repos: [], sessionCount: 0 }])
  })

  afterEach(reset)

  it('does not front main\'s blank draft from a project\'s "+"', () => {
    session.setNewChatWorkspaceTarget(ATLAS)
    session.setCurrentCwd(ATLAS)

    expect(frontUntouchedDraftTab()).toBe(false)

    // Back in Home, the same blank main draft is the new chat again.
    session.setNewChatWorkspaceTarget(null)
    expect(frontUntouchedDraftTab()).toBe(true)
  })

  it('judges a tab by the folder it was opened in, not the folder the gateway reports', () => {
    session.$selectedStoredSessionId.set('loaded-chat')
    // A blank project tab: never fronted for a generic new chat.
    noteDraftTabFolder('rt-e', ATLAS)
    openTile('proj-e', 'rt-e', 0, 'sessions', ATLAS)
    // A tab with no recorded folder falls back to its live folder.
    openTile('draft-a', 'rt-a', 0, 'sessions', `${ATLAS}/src`)

    expect(frontUntouchedDraftTab()).toBe(false)

    // A Home tab whose gateway fallback folder happens to sit inside a project is still Home.
    noteDraftTabFolder('rt-d', '')
    openTile('home-d', 'rt-d', 0, 'sessions', `${ATLAS}/launch-dir`)
    openTile('bot-c', 'rt-c', 1)
    expect(frontUntouchedDraftTab()).toBe(true)
    expect(activePane()).toBe('session-tile:home-d')
  })

  it('goes back to the blank tab whose older gateway refused the default folder', async () => {
    const refusal = new JsonRpcGatewayError('invalid_params', {
      code: 4001,
      data: { reason: 'invalid_params', field: 'cwd', detail: 'must be an absolute path to an existing directory' }
    })
    const send = vi
      .fn()
      .mockRejectedValueOnce(refusal)
      .mockResolvedValueOnce({ session_id: 'rt-d', stored_session_id: 'home-d' })

    session.$connection.set({ baseUrl: 'http://gateway', mode: 'remote' } as never)
    session.applyConfiguredDefaultProjectDir(ATLAS)
    session.$selectedStoredSessionId.set('loaded-chat')
    await createNewSessionTile(null, { cwd: ATLAS, cwd_explicit: false }, send, null)
    openTile('home-d', 'rt-d', 0, 'sessions', '/srv/gateway')

    // The tab strip's "+" and an agent's both ask for the default folder again.
    expect(frontUntouchedDraftTab()).toBe(true)
    expect(frontUntouchedDraftTab({ profile: 'default' })).toBe(true)
    // The tab is in Home, so it is not the one a "+" naming that folder opens.
    expect(frontUntouchedDraftTab({ cwd: ATLAS, profile: 'default' })).toBe(false)

    // A corrected default gets its own tab, in the same project or in none: this one would still run in Home.
    for (const corrected of [`${ATLAS}/checkout`, '/srv/new']) {
      session.applyConfiguredDefaultProjectDir(corrected)
      expect(frontUntouchedDraftTab()).toBe(false)
      expect(frontUntouchedDraftTab({ profile: 'default' })).toBe(false)
    }

    // With no default, a new chat starts in Home, where the tab is.
    session.applyConfiguredDefaultProjectDir(null)
    expect(frontUntouchedDraftTab()).toBe(true)
    expect(frontUntouchedDraftTab({ profile: 'default' })).toBe(true)

    session.applyConfiguredDefaultProjectDir(ATLAS)
    noteDraftTabFolder('rt-d', '/srv/other')
    expect(frontUntouchedDraftTab({ profile: 'default' })).toBe(false)
  })

  it('stops fronting a blank Home tab once the user moves it into a project', async () => {
    session.$selectedStoredSessionId.set('loaded-chat')
    noteDraftTabFolder('rt-d', '')
    openTile('home-d', 'rt-d', 0, 'sessions', '/home/user')
    openTile('bot-c', 'rt-c', 1)
    expect(frontUntouchedDraftTab()).toBe(true)

    // The status-bar / composer folder menu moves the tab through changeSessionCwd.
    const requestGateway = vi.fn(async () => ({ branch: '', cwd: ATLAS }))
    const { result } = renderHook(() =>
      useCwdActions({ activeSessionIdRef: { current: null }, requestGateway: requestGateway as never })
    )

    await act(() => result.current.changeSessionCwd(ATLAS, 'rt-d'))

    expect(requestGateway).toHaveBeenCalledWith('session.cwd.set', { cwd: ATLAS, session_id: 'rt-d' })
    states.focusOpenSession('bot-c', { workspaceMode: 'sessions' })
    expect(frontUntouchedDraftTab()).toBe(false)
  })
})
