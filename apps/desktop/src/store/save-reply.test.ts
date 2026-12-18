import { beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => {
  const gateway = {
    request: vi.fn(async (..._args: unknown[]) => ({
      project: { name: 'Tracker' },
      source: { label: 'reply-abc-42' }
    }))
  }

  return {
    gateway,
    notify: vi.fn(),
    notifyError: vi.fn(),
    owned: vi.fn(
      async (_sid: string, request: typeof gateway.request, method: string, params: Record<string, unknown>) =>
        request(method, params)
    )
  }
})

vi.mock('@/store/gateway', () => ({ $gateway: { get: () => state.gateway } }))
vi.mock('@/store/notifications', () => ({ notify: state.notify, notifyError: state.notifyError }))
vi.mock('@/store/session-states', () => ({ requestForOwnedSession: state.owned }))

import { saveReplyToProject } from './save-reply'

const copy = {
  saveToProjectFailed: 'Could not save to project',
  savedToProject: (project: string, label: string) => `Saved to ${project} as @source:${label}`
}

describe('saveReplyToProject', () => {
  beforeEach(() => vi.clearAllMocks())

  it('addresses the stored row through the owning session and names where it landed', async () => {
    await saveReplyToProject('rt-1', 42, copy)

    expect(state.owned).toHaveBeenCalledWith('rt-1', expect.any(Function), 'projects.save_reply', {
      message_id: 42,
      session_id: 'rt-1'
    })
    expect(state.notify).toHaveBeenCalledWith({ kind: 'success', message: 'Saved to Tracker as @source:reply-abc-42' })
  })

  it('lets the backend pick the newest reply for a live bubble and reports a refusal', async () => {
    state.gateway.request.mockRejectedValueOnce(new Error('this chat is not in a project'))

    expect(await saveReplyToProject('rt-1', undefined, copy)).toBeNull()
    expect(state.gateway.request).toHaveBeenCalledWith('projects.save_reply', { session_id: 'rt-1' })
    expect(state.notifyError).toHaveBeenCalledWith(expect.any(Error), 'Could not save to project')
  })
})
