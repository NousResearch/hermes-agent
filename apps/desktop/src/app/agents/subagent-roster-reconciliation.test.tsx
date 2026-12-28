import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import * as gateway from '@/store/gateway'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { AgentsView } from './index'

Element.prototype.animate = vi.fn(() => ({ cancel() {} }) as Animation)

afterEach(() => {
  cleanup()
  $subagentsBySession.set({})
  _resetSessionOwnerHintsForTests()
  vi.restoreAllMocks()
})

it('reconciles background sessions on their own owners without deleting live tool fallback rows', async () => {
  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (connectionId, _profile, method) => {
    expect(method).toBe('subagent.list')

    return {
      subagents: connectionId === 'remote-live' ? [{ subagent_id: 'live-worker', goal: 'Live work', status: 'running' }] : []
    } as never
  })

  setSessionOwnerHint('stale-parent', { connectionId: 'remote-stale', profile: 'research' })
  setSessionOwnerHint('live-parent', { connectionId: 'remote-live', profile: 'research' })
  upsertSubagent('stale-parent', { subagent_id: 'stale-worker', goal: 'Stale work', status: 'running' })
  upsertSubagent('stale-parent', { subagent_id: 'delegate-tool:unrelated:0', goal: 'Tool fallback', status: 'running' })
  upsertSubagent('live-parent', { subagent_id: 'live-worker', goal: 'Live work', status: 'running' })

  render(<AgentsView onClose={vi.fn()} />)

  expect(screen.getByText('Stale work')).toBeTruthy()
  expect(screen.getByText('Live work')).toBeTruthy()

  await waitFor(() => expect(screen.queryByText('Stale work')).toBeNull())
  expect(screen.getByText('Live work')).toBeTruthy()
  expect(screen.getByText('Tool fallback')).toBeTruthy()
  expect(request).toHaveBeenCalledWith('remote-stale', 'research', 'subagent.list', { session_id: 'stale-parent' })
  expect(request).toHaveBeenCalledWith('remote-live', 'research', 'subagent.list', { session_id: 'live-parent' })
})

it('ignores a snapshot from an owner that changed before the read returned', async () => {
  const pending = Promise.withResolvers<never>()
  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockReturnValue(pending.promise)
  setSessionOwnerHint('parent', { connectionId: 'remote-old', profile: 'research' })
  upsertSubagent('parent', { subagent_id: 'worker', goal: 'Work', status: 'running' })
  render(<AgentsView onClose={vi.fn()} />)
  await waitFor(() => expect(request).toHaveBeenCalledWith('remote-old', 'research', 'subagent.list', { session_id: 'parent' }))
  act(() => setSessionOwnerHint('parent', { connectionId: 'remote-new', profile: 'research' }))
  await act(async () => pending.resolve({ subagents: [] } as never))
  expect(screen.getByText('Work')).toBeTruthy()
})

it('does not request a native roster for a tool-only fallback session', () => {
  const request = vi.spyOn(gateway, 'requestGatewayForAgent')
  setSessionOwnerHint('parent', { connectionId: 'remote', profile: 'research' })
  upsertSubagent('parent', { subagent_id: 'delegate-tool:active-call:0', goal: 'Fallback work', status: 'running' })
  render(<AgentsView onClose={vi.fn()} />)
  expect(screen.getByText('Fallback work')).toBeTruthy()
  expect(request).not.toHaveBeenCalled()
})
