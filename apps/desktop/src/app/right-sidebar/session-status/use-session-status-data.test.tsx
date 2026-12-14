// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $liveWorkRoster, $liveWorkRosterRoutes, setLiveWorkRosterSource } from '@/store/live-work-roster'
import {
  $activeSessionId,
  $currentBranch,
  $currentCwd,
  $currentFastMode,
  $currentModel,
  $currentProvider,
  $messages,
  $selectedStoredSessionId,
  $sessions,
  $yoloActive,
  forgetSessionOwnerHintsForConnection,
  setSessionOwnerHint
} from '@/store/session'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession, type SubagentProgress } from '@/store/subagents'
import { $todosBySession } from '@/store/todos'
import type { SessionInfo } from '@/types/hermes'

import { useSessionStatusData } from './use-session-status-data'

const message = (id: string): ChatMessage => ({ id, parts: [], role: 'user' })

const subagent = (id: string, goal: string, over: Partial<SubagentProgress> = {}): SubagentProgress => ({
  filesRead: [],
  filesWritten: [],
  goal,
  id,
  parentId: null,
  startedAt: 100,
  status: 'running',
  stream: [],
  taskCount: 2,
  taskIndex: 0,
  updatedAt: 100,
  ...over
})

function reset() {
  clearAllSessionStates()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  $sessions.set([])
  $messages.set([])
  $currentModel.set('')
  $currentProvider.set('')
  $currentCwd.set('')
  $currentBranch.set('')
  $currentFastMode.set(false)
  $yoloActive.set(false)
  $subagentsBySession.set({})
  $todosBySession.set({})
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
}

/** Put `storedId` in a split tile and focus it, so the focused chat is NOT the primary one. */
function focusTile(storedId: string) {
  $sessionTiles.set([{ storedSessionId: storedId }])
  $layoutTree.set(group(['workspace', `session-tile:${storedId}`], { active: `session-tile:${storedId}`, id: 'g1' }))
  noteActiveTreeGroup('g1')
}

beforeEach(reset)
afterEach(() => {
  cleanup()
  reset()
})

describe('useSessionStatusData (real, unmocked stores)', () => {
  it('mounts a fresh draft without an infinite render loop', () => {
    const { result } = renderHook(() => useSessionStatusData())

    expect(result.current.focusedId).toBeNull()
    expect(result.current.runtimeId).toBeNull()
    expect(result.current.materials.turns).toBe(0)
    expect(result.current.env.remote).toBe(false)
  })

  it('resolves a live primary session: model, cwd, messages, todos, subagents', () => {
    $selectedStoredSessionId.set('chat-a')
    $activeSessionId.set('rt-a')
    publishSessionState('rt-a', { ...createClientSessionState('chat-a'), busy: true })
    $messages.set([message('m1')])
    $currentModel.set('claude-x')
    $currentCwd.set('/repo')
    $todosBySession.set({ 'rt-a': [{ content: 'Do it', id: 't1', status: 'in_progress' }] })
    $subagentsBySession.set({ 'rt-a': [subagent('s1', 'Audit deps')] })

    const { result } = renderHook(() => useSessionStatusData())

    expect(result.current.runtimeId).toBe('rt-a')
    expect(result.current.env).toMatchObject({ cwd: '/repo', model: 'claude-x' })
    expect(result.current.materials.turns).toBe(1)
    expect(result.current.activeWork.todos.map(todo => todo.id)).toEqual(['t1'])
    expect(result.current.activeWork.subagents.map(item => item.goal)).toEqual(['Audit deps'])
  })

  it('still reads $messages and the primary env for a cold primary session without a state slice', () => {
    $selectedStoredSessionId.set('chat-cold')
    $messages.set([message('m1'), message('m2')])
    $currentModel.set('claude-cold')
    $currentCwd.set('/cold')

    const { result } = renderHook(() => useSessionStatusData())

    expect(result.current.runtimeId).toBeNull()
    expect(result.current.materials.turns).toBe(2)
    expect(result.current.env).toMatchObject({ cwd: '/cold', model: 'claude-cold' })
  })

  it("does not lend the primary session's environment to an unbound cold secondary tile", () => {
    $selectedStoredSessionId.set('chat-a')
    $activeSessionId.set('rt-a')
    $currentModel.set('primary-model')
    $currentProvider.set('primary-provider')
    $currentCwd.set('/primary')
    $currentBranch.set('primary-branch')
    $currentFastMode.set(true)
    $yoloActive.set(true)
    $messages.set([message('p1')])
    $sessions.set([{ cwd: '/tile-row', id: 'chat-b', model: 'tile-model' } as SessionInfo])
    focusTile('chat-b')

    const { result } = renderHook(() => useSessionStatusData())

    expect(result.current.focusedId).toBe('chat-b')
    expect(result.current.runtimeId).toBeNull()
    expect(result.current.env).toMatchObject({
      branch: '',
      cwd: '/tile-row',
      fast: false,
      model: 'tile-model',
      provider: '',
      yolo: false
    })
    expect(result.current.materials.turns).toBe(0)
  })

  it('lets the reconciled subagent summary override stale raw rows and add roster-only children', () => {
    $selectedStoredSessionId.set('s-stale')
    $activeSessionId.set('rt-stale')
    publishSessionState('rt-stale', { ...createClientSessionState('s-stale'), busy: false })
    $subagentsBySession.set({
      'rt-stale': [
        subagent('old-1', 'Finished child 1', { updatedAt: 100 }),
        subagent('old-2', 'Finished child 2', { updatedAt: 100 })
      ]
    })
    setLiveWorkRosterSource(
      'local',
      [
        {
          background: 0,
          session_id: 's-stale',
          subagents: 1,
          tasks: [{ goal: 'Current live child', started_at: 300, status: 'running', subagent_id: 'new-3' }]
        }
      ],
      500,
      ['s-stale']
    )

    const { result } = renderHook(() => useSessionStatusData())

    expect(result.current.activeWork.subagents.map(item => `${item.id}:${item.goal}`)).toEqual([
      'new-3:Current live child'
    ])
  })

  it('reacts when a remote owner hint arrives for an already-mounted cold chat', () => {
    $selectedStoredSessionId.set('s-late-owner')
    $activeSessionId.set(null)

    const { result } = renderHook(() => useSessionStatusData())

    expect(result.current.env.remote).toBe(false)

    act(() => {
      setSessionOwnerHint('s-late-owner', { connectionId: 'remote-box', mode: 'remote', profile: 'default' })
    })

    expect(result.current.env.remote).toBe(true)
    forgetSessionOwnerHintsForConnection('remote-box')
  })
})
