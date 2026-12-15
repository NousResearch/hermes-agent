import { cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { createClientSessionState } from '@/lib/chat-runtime'
import { _resetCodingStatusForTests, refreshRepoStatus } from '@/store/coding-status'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import { $projectTree, $worktreeDialog } from '@/store/projects'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  commitWorkspaceCwdForSelectedSession,
  forgetSessionOwnerHintsForSession,
  setSessionOwnerHint
} from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { useKeybinds } from './use-keybinds'

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

const repo = 'D:\\Projects\\ActualRepo'
const runtimeId = 'runtime-1'
const chatId = 'started-chat'
const probe = vi.fn(async (cwd: string) =>
  /actualrepo$|other-repo$/.test(cwd.toLowerCase()) ? { branch: 'main', files: [] } : null
)

beforeEach(() => {
  vi.stubGlobal('hermesDesktop', { git: { repoStatus: probe } })
  probe.mockClear()
  _resetCodingStatusForTests()
  $projectScope.set(ALL_PROJECTS)
})

afterEach(() => {
  cleanup()
  forgetSessionOwnerHintsForSession(chatId)
  $sessionStates.set({})
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  commitWorkspaceCwdForSelectedSession('')
  $projectScope.set(ALL_PROJECTS)
  $projectTree.set([])
  $worktreeDialog.set(null)
  _resetCodingStatusForTests()
  vi.unstubAllGlobals()
})

function startedChat(workspace: string, cwd: string) {
  $selectedStoredSessionId.set(chatId)
  $activeSessionId.set(runtimeId)
  const state = createClientSessionState(chatId, [
    { id: 'sent', parts: [{ text: 'Which repo is this?', type: 'text' }], role: 'user' },
    { id: 'reply', parts: [{ text: 'This is your project.', type: 'text' }], role: 'assistant' }
  ])
  $sessionStates.set({ [runtimeId]: { ...state, cwd } })
  commitWorkspaceCwdForSelectedSession(workspace)
}

function pressNewWorktree() {
  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )
  const event = new KeyboardEvent('keydown', {
    bubbles: true,
    cancelable: true,
    code: 'KeyB',
    ctrlKey: true,
    key: 'B',
    shiftKey: true
  })
  document.body.dispatchEvent(event)
  expect(event.defaultPrevented).toBe(true)
}

it.each(['', 'D:\\Projects\\missing'])('uses the started chat’s selected repo when runtime cwd is %j', async cwd => {
  startedChat(repo, cwd)
  pressNewWorktree()
  await waitFor(() => expect($worktreeDialog.get()?.repoPath).toBe(repo))
})

it('uses a valid live cwd over the selected workspace and shares its Windows cache key', async () => {
  await refreshRepoStatus('D:/Projects/ActualRepo')
  startedChat('D:\\Projects\\other-repo', 'd:\\Projects\\ActualRepo')
  pressNewWorktree()
  await waitFor(() => expect($worktreeDialog.get()?.repoPath).toBe('d:\\Projects\\ActualRepo'))
  expect(probe.mock.calls).toEqual([['D:/Projects/ActualRepo']])
})

it('does not use an unrelated entered Git project from a non-Git chat', async () => {
  $projectTree.set([{ id: 'other', label: 'Other', path: '/other-repo', repos: [], sessionCount: 0 }])
  $projectScope.set('other')
  startedChat('/plain-folder', '/plain-folder')
  await refreshRepoStatus('/plain-folder')
  pressNewWorktree()
  await new Promise<void>(resolve => queueMicrotask(resolve))
  expect($worktreeDialog.get()).toBeNull()
  expect(probe).not.toHaveBeenCalledWith('/other-repo')
})

it('still opens for an unsent chat with a selected Git workspace', async () => {
  commitWorkspaceCwdForSelectedSession(repo)
  pressNewWorktree()
  await waitFor(() => expect($worktreeDialog.get()?.repoPath).toBe(repo))
})

it('probes a foreign chat’s workspace on its owner, not the matching local path', async () => {
  const owner = { connectionId: 'studio', profile: 'research' }
  const api = vi.fn(async (request: HermesApiRequest) =>
    request.path.startsWith('/api/git/status?') ? { branch: 'studio-main', files: [] } : null
  )
  vi.stubGlobal('hermesDesktop', { api, git: { repoStatus: probe } })
  await refreshRepoStatus(repo)
  startedChat(repo, '')
  setSessionOwnerHint(chatId, owner)

  pressNewWorktree()

  await waitFor(() => expect($worktreeDialog.get()).toMatchObject({ owner, repoPath: repo }))
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({ ...owner, path: expect.stringMatching(/^\/api\/git\/status\?/) })
  )
})
