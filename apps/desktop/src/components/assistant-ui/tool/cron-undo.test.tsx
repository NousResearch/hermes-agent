// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render as renderBare, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactElement } from 'react'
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

const getCronJobsAs = vi.fn(async (_owner: object) => [{ id: '0a1b2c3d4e5f' }, { id: 'abcdef012345' }])

const getCronJobAs = vi.fn(async (id: string, _owner: object) => ({ id }))

vi.mock('@/api/cron', async importActual => ({
  ...(await importActual<typeof CronApi>()),
  getCronJobAs: (id: string, owner: object) => getCronJobAs(id, owner),
  getCronJobsAs: (owner: object) => getCronJobsAs(owner),
  deleteCronJob: (id: string, scope?: CronOwnerScope, undoSession?: string) => deleteCronJob(id, scope, undoSession)
}))
vi.mock('@/app/chat/session-view', () => ({ useSessionView: () => ({ $storedId }) }))
vi.mock('@/store/connection-request', () => ({
  connectionOwnerFor: (sessionId: string, method: string) => connectionOwnerFor(sessionId, method)
}))

const { CronUndoAction, CronUndoOnReply, cronUndoJobId } = await import('./cron-undo')

let queryClient = new QueryClient()

const render = (ui: ReactElement) => renderBare(<QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>)

describe('Undo on a job Hermes saved without a card', () => {
  afterEach(() => {
    cleanup()
    deleteCronJob.mockClear()
    connectionOwnerFor.mockClear()
    getCronJobsAs.mockClear()
    getCronJobAs.mockClear()
    queryClient = new QueryClient()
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
    connectionOwnerFor.mockResolvedValue({ connectionId, profile: 'work' })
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
      connectionOwnerFor.mockResolvedValue({ connectionId: 'tile-gw', profile: 'work' })
      setApiRequestConnection(null)
      vi.unstubAllGlobals()
    }
  })

  it('removes nothing when the owner cannot be resolved', async () => {
    connectionOwnerFor.mockResolvedValue(null as never)

    try {
      render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
      await waitFor(() => expect(screen.getByRole('button', { name: 'Could not remove' })).toBeTruthy())
      expect(deleteCronJob).not.toHaveBeenCalled()
    } finally {
      connectionOwnerFor.mockResolvedValue({ connectionId: 'tile-gw', profile: 'work' })
    }
  })

  it.each([
    ['404: {"detail":"Job not found"}', 'Removed'],
    ['500: Internal Server Error', 'Could not remove']
  ])('a delete answered %s reads %s', async (message, label) => {
    deleteCronJob.mockRejectedValueOnce(new Error(message))
    render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(screen.getByText(label)).toBeTruthy())
  })

  it('stays removed when the chat is closed mid-delete and reopened, before and after the delete lands', async () => {
    let land = (_result: { ok: boolean }) => {}
    deleteCronJob.mockImplementationOnce(() => new Promise(resolve => (land = resolve)))

    const first = render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await waitFor(() => expect(deleteCronJob).toHaveBeenCalledOnce())
    first.unmount()

    const second = render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    const button = screen.getByRole<HTMLButtonElement>('button', { name: 'Undo' })
    expect(button.disabled).toBe(true)
    land({ ok: true })
    await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())
    second.unmount()

    render(<CronUndoAction jobId="0a1b2c3d4e5f" />)
    expect(screen.getByText('Removed')).toBeTruthy()
    expect(deleteCronJob).toHaveBeenCalledOnce()
  })

  it("asks the chat's owner after a restart: one list for every row, and only its own 'not found' counts", async () => {
    // Gone; live but missing from the list; unreadable. Only the first loses its Undo.
    getCronJobAs.mockImplementation(async id => {
      if (id === 'dead00000001') {
        throw new Error('404: {"detail":"Job not found"}')
      }

      if (id === 'dead00000003') {
        throw new Error('404: {"detail":"Profile not found"}')
      }

      return { id }
    })

    const ids = ['0a1b2c3d4e5f', 'abcdef012345', 'dead00000001', 'dead00000002', 'dead00000003']

    try {
      render(ids.map(id => <CronUndoAction jobId={id} key={id} />) as never)
      await waitFor(() => expect(screen.getAllByRole('button', { name: 'Undo' })).toHaveLength(4))
      await waitFor(() => expect(queryClient.isFetching()).toBe(0))
      // A completed one-shot can disappear through ordinary retention, without an Undo click.
      expect(screen.queryByText('Removed')).toBeNull()
      expect(getCronJobsAs).toHaveBeenCalledExactlyOnceWith({ connectionId: 'tile-gw', profile: 'work' })
      expect(getCronJobAs.mock.calls.map(([id]) => id)).toEqual(ids.slice(2))
    } finally {
      getCronJobAs.mockImplementation(async id => ({ id }))
    }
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
