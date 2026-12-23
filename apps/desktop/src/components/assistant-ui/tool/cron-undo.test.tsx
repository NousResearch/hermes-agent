// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render as renderBare, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import type * as CronApi from '@/api/cron'
import type { CronOwnerScope } from '@/api/cron'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $profiles } from '@/store/profile'
import { $sessions, _resetSessionOwnerHintsForTests, setConnection } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

const deleteCronJob = vi.fn(async (_id: string, _scope?: CronOwnerScope, _undoSession?: string) => ({ ok: true }))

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

const { CronUndoAction, CronUndoOnReply, cronUndoJobId } = await import('./cron-undo')

let queryClient = new QueryClient()

type Owner = { connectionId?: string; profile?: string; profileOnly?: boolean }

const TILE: Owner = { connectionId: 'tile-gw', profile: 'work' }

const inChat = (ui: ReactElement, owner: Owner) => (
  <QueryClientProvider client={queryClient}>
    <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, ...owner }}>{ui}</ComposerScopeProvider>
  </QueryClientProvider>
)

const render = (ui: ReactElement, owner = TILE) => renderBare(inChat(ui, owner))

describe('Undo on a job Hermes saved without a card', () => {
  afterEach(() => {
    cleanup()
    deleteCronJob.mockClear()
    $sessions.set([])
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
    _resetSessionOwnerHintsForTests({ storage: true })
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
    expect(deleteCronJob).toHaveBeenCalledExactlyOnceWith(
      '0a1b2c3d4e5f',
      { connectionId: 'tile-gw', profile: 'work' },
      'stored-1'
    )
  })

  it.each([
    // The scope names the primary for a chat known only by its profile; pinning it would skip that
    // profile's own remote override, so the request goes by profile alone.
    ['a bare profile, by profile alone', 'primary-gw', undefined, true],
    ['the primary, when the chat was opened on it', 'primary-gw', 'primary-gw', false],
    ['its own connection', 'tile-gw', 'tile-gw', false]
  ])('sends the delete to %s', async (_owner, connectionId, sent, profileOnly) => {
    const { deleteCronJob: send } = await vi.importActual<typeof CronApi>('@/api/cron')
    const api = vi.fn(async (_request: Record<string, unknown>) => ({ ok: true }))
    vi.stubGlobal('hermesDesktop', { api })
    setApiRequestConnection('remote-1')
    deleteCronJob.mockImplementationOnce(send)

    try {
      render(<CronUndoAction jobId="0a1b2c3d4e5f" />, { connectionId, profile: 'work', profileOnly })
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

  describe('in a chat its surface names no owner for (archived, or a delegate child, opened by id)', () => {
    const api = vi.fn(async (_request: { path: string }): Promise<unknown> => ({}))
    const found = (row: object) => async () => ({ ...makeSessionInfo({ id: 'stored-1' }), ...row })
    const missing = async () => Promise.reject(new Error('404: {"detail":"Session not found"}'))
    const rows = ['0a1b2c3d4e5f', 'abcdef012345'].map(id => <CronUndoAction jobId={id} key={id} />) as never

    beforeEach(() => {
      api.mockReset()
      vi.stubGlobal('hermesDesktop', { api, connections: { list: vi.fn() } })
      $profiles.set([{ name: 'default' }, { name: 'work' }] as never)
      $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
    })

    afterEach(() => {
      vi.unstubAllGlobals()
      $profiles.set([])
      setConnection(null)
    })

    it.each<[string, object, null | string]>([
      ['archived', { archived: true, profile: 'work' }, null],
      ['delegate child', { is_internal_child: true, profile: 'work' }, null],
      ['archived, on the machine the window is on', { archived: true, profile: 'work' }, 'studio']
    ])('finds the owner once for every row and removes there: %s', async (_what, row, windowOn) => {
      if (windowOn) {
        setConnection({ connectionId: windowOn, mode: 'remote' } as never)
      }

      api.mockImplementation(found(row))
      render(rows, {})
      // Until the owner is known a click could not remove anything.
      expect(screen.getAllByRole<HTMLButtonElement>('button').every(button => button.disabled)).toBe(true)
      await waitFor(() => expect(getCronJobsAs).toHaveBeenCalledOnce())
      fireEvent.click(screen.getAllByRole('button', { name: 'Undo' })[0])
      await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())

      const owner = { connectionId: windowOn, profile: 'work' }
      expect(deleteCronJob).toHaveBeenCalledExactlyOnceWith('0a1b2c3d4e5f', owner, 'stored-1')
      expect(getCronJobsAs).toHaveBeenCalledExactlyOnceWith(owner)
      expect(api).toHaveBeenCalledOnce()
      // Looking it up must not list the chat.
      expect($sessions.get()).toEqual([])
    })

    it('stays apart from its copy, mid-delete and after, and looks again on each return', async () => {
      let land = (_result: { ok: boolean }) => {}
      deleteCronJob.mockImplementationOnce(() => new Promise(resolve => (land = resolve)))
      api.mockImplementation(found({ archived: true, profile: 'work' }))
      const row = <CronUndoAction jobId="0a1b2c3d4e5f" />
      const button = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Undo' })
      const view = render(row, {})
      await waitFor(() => expect(button().disabled).toBe(false))
      fireEvent.click(button())
      await waitFor(() => expect(deleteCronJob).toHaveBeenCalledOnce())

      act(() => view.rerender(inChat(row, TILE)))
      expect(button().disabled).toBe(false)
      // The lookup is dropped on a timer once nothing shows the chat.
      await waitFor(() => expect(queryClient.getQueryCache().findAll({ queryKey: ['chat-owner'] })).toHaveLength(0))
      act(() => view.rerender(inChat(row, {})))
      await waitFor(() => expect(queryClient.isFetching()).toBe(0))
      expect(button().disabled).toBe(true)
      land({ ok: true })
      await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())
      act(() => view.rerender(inChat(row, TILE)))
      expect(button().disabled).toBe(false)
      expect(api).toHaveBeenCalledTimes(2)
    })

    it('removes and reads nothing while nothing holds the chat, then works once it is found', async () => {
      api.mockImplementation(missing)
      render(<CronUndoAction jobId="0a1b2c3d4e5f" />, {})
      await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button').disabled).toBe(false))
      api.mockImplementation(found({ archived: true, profile: 'work' }))
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
      await waitFor(() => expect(getCronJobsAs).toHaveBeenCalledOnce())
      expect(deleteCronJob).not.toHaveBeenCalled()
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
      await waitFor(() => expect(screen.getByText('Removed')).toBeTruthy())
    })

    it('says so when nothing ever holds the chat', async () => {
      api.mockImplementation(missing)
      render(<CronUndoAction jobId="0a1b2c3d4e5f" />, {})
      await waitFor(() => expect(screen.getByRole<HTMLButtonElement>('button').disabled).toBe(false))
      fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
      await waitFor(() => expect(screen.getByRole('button', { name: 'Could not remove' })).toBeTruthy())
      expect(deleteCronJob).not.toHaveBeenCalled()
      expect(getCronJobsAs).not.toHaveBeenCalled()
    })
  })

  // Copying a profile to another machine keeps every chat and job id.
  it.each<[string, Owner, Owner]>([
    ['another machine', TILE, { connectionId: 'copy-gw', profile: 'work' }],
    ['another profile', TILE, { connectionId: 'tile-gw', profile: 'home' }],
    ['another profile-only owner', { profile: 'work' }, { profile: 'home' }],
    [
      'a profile-only owner once the primary moves',
      { connectionId: 'primary-1', profile: 'work', profileOnly: true },
      { connectionId: 'primary-2', profile: 'work', profileOnly: true }
    ]
  ])('keeps one chat apart from its copy on %s, in place and reopened, mid-delete and after', async (_what, a, b) => {
    const sentTo = (owner: Owner) => ({
      connectionId: owner.profileOnly ? null : (owner.connectionId ?? null),
      profile: owner.profile
    })

    const lands: ((result: { ok: boolean }) => void)[] = []
    deleteCronJob.mockImplementation(() => new Promise(resolve => lands.push(resolve)))
    const row = <CronUndoAction jobId="0a1b2c3d4e5f" />
    const button = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Undo' })

    try {
      const view = render(row, a)

      const show = (owner: Owner) => view.rerender(inChat(row, owner))

      // The cache tells its observers on a later timer.
      const land = (index: number) =>
        act(async () => {
          lands[index]({ ok: true })
          await new Promise(resolve => setTimeout(resolve, 20))
        })

      fireEvent.click(button())
      await waitFor(() => expect(deleteCronJob).toHaveBeenCalledOnce())

      act(() => show(b))
      expect(button().disabled).toBe(false)
      act(() => show(a))
      expect(button().disabled).toBe(true)
      act(() => show(b))
      await land(0)
      expect(button().disabled).toBe(false)

      // The copy's own store was read, and its own Undo removes its own job.
      expect(getCronJobsAs.mock.calls.map(([owner]) => owner)).toEqual([sentTo(a), sentTo(b)])
      fireEvent.click(button())
      await waitFor(() => expect(deleteCronJob).toHaveBeenCalledTimes(2))
      expect(deleteCronJob.mock.calls.map(([, owner]) => owner)).toEqual([sentTo(a), sentTo(b)])

      act(() => show(a))
      expect(screen.getByText('Removed')).toBeTruthy()
      view.unmount()

      const reopened = render(row, b)
      expect(button().disabled).toBe(true)
      await land(1)
      expect(screen.getByText('Removed')).toBeTruthy()
      reopened.unmount()
      expect(getCronJobsAs).toHaveBeenCalledTimes(2)
    } finally {
      deleteCronJob.mockImplementation(async () => ({ ok: true }))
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
