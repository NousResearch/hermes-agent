// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import type * as CronApi from '@/api/cron'
import type { CronOwnerScope } from '@/api/cron'

const deleteCronJob = vi.fn(async (_id: string, _scope?: CronOwnerScope, _undoSession?: string) => ({ ok: true }))

const connectionOwnerFor = vi.fn(async (_sessionId: string, _method: string) => ({
  connectionId: 'tile-gw' as null | string,
  profile: 'work'
}))

const $storedId = atom<null | string>('stored-1')

vi.mock('@/api/cron', () => ({
  deleteCronJob: (id: string, scope?: CronOwnerScope, undoSession?: string) => deleteCronJob(id, scope, undoSession)
}))
vi.mock('@/app/chat/session-view', () => ({ useSessionView: () => ({ $storedId }) }))
vi.mock('@/store/connection-request', () => ({
  connectionOwnerFor: (sessionId: string, method: string) => connectionOwnerFor(sessionId, method)
}))

const { CronUndoAction, CronUndoOnReply, cronUndoJobId } = await import('./cron-undo')

describe('Undo on a job Hermes saved without a card', () => {
  afterEach(() => {
    cleanup()
    deleteCronJob.mockClear()
    connectionOwnerFor.mockClear()
  })

  it('reads only the structured undo field of a successful cron create', () => {
    const line = 'Scheduled "Call the bank" (once, Tue Dec 08 09:00 PST). Undo: /cron remove 0a1b2c3d4e5f'
    const saved = { success: true, tell_user: line, undo: { job_id: '0a1b2c3d4e5f' } }
    expect(cronUndoJobId('cronjob_manage', saved)).toBe('0a1b2c3d4e5f')
    expect(cronUndoJobId('cronjob', JSON.stringify(saved))).toBe('0a1b2c3d4e5f')
    // The current field name; `undo` above is what older transcripts carry.
    expect(cronUndoJobId('cronjob_manage', { success: true, saved_without_card: { job_id: 'abcdef012345' } })).toBe(
      'abcdef012345'
    )
    // The same words quoted in a list result, a page fetched through the bridge, or another tool: no button.
    expect(cronUndoJobId('cronjob_manage', { success: true, jobs: [{ prompt_preview: line }] })).toBeUndefined()
    expect(cronUndoJobId('tool_call', JSON.stringify(saved))).toBeUndefined()
    expect(cronUndoJobId('terminal', saved)).toBeUndefined()
    expect(cronUndoJobId('cronjob_manage', { ...saved, success: false })).toBeUndefined()
  })

  it("removes exactly that job on the gateway and profile that own the row's session", async () => {
    render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())
    expect(connectionOwnerFor).toHaveBeenCalledWith('stored-1', 'cron.remove')
    expect(deleteCronJob).toHaveBeenCalledExactlyOnceWith(
      '0a1b2c3d4e5f',
      { connectionId: 'tile-gw', profile: 'work' },
      'stored-1'
    )
  })

  it.each([
    ['a bare profile, never the remote the window is on', null, undefined],
    ['its own connection', 'tile-gw', 'tile-gw']
  ])('sends the delete to %s', async (_owner, connectionId, sent) => {
    const { deleteCronJob: send } = await vi.importActual<typeof CronApi>('@/api/cron')
    const api = vi.fn(async (_request: Record<string, unknown>) => ({ ok: true }))
    vi.stubGlobal('hermesDesktop', { api })
    setApiRequestConnection('remote-1')
    connectionOwnerFor.mockResolvedValueOnce({ connectionId, profile: 'work' })
    deleteCronJob.mockImplementationOnce(send)

    try {
      render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
      await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())
      expect(api).toHaveBeenCalledOnce()
      expect(api.mock.calls[0][0]).toMatchObject({
        method: 'DELETE',
        path: '/api/cron/jobs/0a1b2c3d4e5f?profile=work&undo_session=stored-1',
        priority: 'foreground',
        profile: 'work'
      })
      expect(api.mock.calls[0][0].connectionId).toBe(sent)
    } finally {
      setApiRequestConnection(null)
      vi.unstubAllGlobals()
    }
  })

  it('removes nothing when the owner cannot be resolved', async () => {
    connectionOwnerFor.mockResolvedValueOnce(null as never)
    render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull())
    expect(deleteCronJob).not.toHaveBeenCalled()
  })

  it('sits on the reply itself, for a direct or bridged create, so a folded tool row never hides it', () => {
    const saved = (id: string, name: string) =>
      JSON.stringify({ success: true, name, saved_without_card: { job_id: id } })
    const label = { app: 'Hermes', text: 'Schedule a job', name: 'cronjob_manage' }

    render(
      <CronUndoOnReply
        parts={[
          { type: 'text' },
          { type: 'tool-call', toolName: 'cronjob_manage', args: {}, result: saved('0a1b2c3d4e5f', 'Call the bank') },
          {
            type: 'tool-call',
            toolName: 'tool_call',
            args: { hermes_tool_labels: [label] },
            result: saved('abcdef012345', 'Check in')
          },
          // A bridged call the gateway did not label as the cron tool: its output is never a button.
          { type: 'tool-call', toolName: 'tool_call', args: {}, result: saved('fedcba987654', 'Page') }
        ]}
      />
    )

    expect(screen.getAllByRole('button', { name: 'Undo' })).toHaveLength(2)
    expect(screen.getByText('Saved “Call the bank”')).toBeTruthy()
    expect(screen.getByText('Saved “Check in”')).toBeTruthy()
  })
})
