import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesHandoffOutcome } from '@/global'
import { $sessionStates } from '@/store/session-states'

const handoff = vi.fn<(from: string, to: string) => Promise<HermesHandoffOutcome>>()
const notify = vi.fn()
const remoteSessions = new Set<string>()

vi.mock('@/lib/desktop-git', () => ({ desktopGit: () => ({ handoff }) }))
vi.mock('@/store/notifications', () => ({ notify: (n: unknown) => notify(n) }))
vi.mock('@/store/projects', () => ({ refreshWorktrees: () => undefined }))
vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  isSessionRemote: (id: string) => remoteSessions.has(id)
}))

const { chatBusyIn, runHandoff, setSessionRehome } = await import('./worktree-handoff')

const MOVED: HermesHandoffOutcome = { branch: 'feat', moved: 2, ok: true, recoveryRef: 'abc123', to: '/repo' }
const REQUEST = { cwd: '/repo/.worktrees/x', from: '/repo/.worktrees/x', to: '/repo' }

afterEach(() => {
  handoff.mockReset()
  notify.mockReset()
  remoteSessions.clear()
  $sessionStates.set({})
})

describe('runHandoff when the chat cannot follow', () => {
  it('reports success only after the work really came back', async () => {
    const off = setSessionRehome(async () => false)
    handoff.mockResolvedValueOnce(MOVED).mockResolvedValueOnce({ ...MOVED, to: REQUEST.from })

    const result = await runHandoff(REQUEST)
    off()

    expect(handoff).toHaveBeenLastCalledWith(REQUEST.to, REQUEST.from)
    expect(result).toMatchObject({ code: 'not-followed', ok: false, returned: true })
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning' }))
  })

  it.each([
    ['blocked', undefined],
    ['unwound', undefined],
    ['unwind-failed', 'rev999']
  ] as const)('surfaces a %s move-back as a failure, never as "work returned"', async (code, recoveryRef) => {
    const off = setSessionRehome(async () => false)
    handoff
      .mockResolvedValueOnce(MOVED)
      .mockResolvedValueOnce({ code, message: 'source changed meanwhile', ok: false, recoveryRef })

    const result = await runHandoff(REQUEST)
    off()

    expect(result).toMatchObject({ code: 'not-followed', ok: false, returned: false })
    expect(notify).toHaveBeenCalledTimes(1)
    const shown = notify.mock.calls[0][0]
    expect(shown).toMatchObject({ kind: 'error', persistent: true })
    expect(shown.message).toContain(recoveryRef ?? 'source changed meanwhile')
    expect(shown.title).not.toBe('Work returned')
  })
})

describe('chatBusyIn', () => {
  const busy = { busy: true, cwd: '/repo' }

  it('counts a local running chat in the checkout', () => {
    $sessionStates.set({ 'rt-local': { ...busy, storedSessionId: 's-local' } as never })

    expect(chatBusyIn(['/repo'], ['/repo'])).toBe(true)
  })

  it('ignores a running chat owned by a remote machine with the same path', () => {
    remoteSessions.add('s-remote')
    $sessionStates.set({ 'rt-remote': { ...busy, storedSessionId: 's-remote' } as never })

    expect(chatBusyIn(['/repo'], ['/repo'])).toBe(false)
  })
})
