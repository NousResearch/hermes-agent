// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

const deleteCronJob = vi.fn(async (_id: string, _scope?: unknown) => ({ ok: true }))

const connectionOwnerFor = vi.fn(async (_sessionId: string, _method: string) => ({
  connectionId: 'tile-gw' as null | string,
  profile: 'work'
}))

const $storedId = atom<null | string>('stored-1')

vi.mock('@/api/cron', () => ({ deleteCronJob: (id: string, scope?: unknown) => deleteCronJob(id, scope) }))
vi.mock('@/app/chat/session-view', () => ({ useSessionView: () => ({ $storedId }) }))
vi.mock('@/store/connection-request', () => ({
  connectionOwnerFor: (sessionId: string, method: string) => connectionOwnerFor(sessionId, method)
}))

const { CronUndoAction, cronUndoJobId } = await import('./cron-undo')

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
    expect(deleteCronJob).toHaveBeenCalledExactlyOnceWith('0a1b2c3d4e5f', { connectionId: 'tile-gw', profile: 'work' })
  })

  it('removes nothing when the owner cannot be resolved', async () => {
    connectionOwnerFor.mockResolvedValueOnce(null as never)
    render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull())
    expect(deleteCronJob).not.toHaveBeenCalled()
  })
})
