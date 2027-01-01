import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { ComposerAttachment } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, $sessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'

// A queued row carrying a Library chip (one queued before queues refused them) through the real
// submit: a send that starts now rechecks the file on its owner, and one the owner would admit
// behind work (past that check) is refused before any request.

const stat = vi.hoisted(() => vi.fn())

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<object>()),
  desktopFsGatewayApi: stat
}))

const BYTES = 'data:text/plain;base64,UTQ='

const chip: ComposerAttachment = {
  detail: '/work/q4.xlsx',
  id: 'file:q4',
  kind: 'file',
  label: 'q4.xlsx',
  libraryRevision: { owner: { connectionId: 'local', profile: 'default' }, sessionId: 'older-chat', stamp: 'v1' },
  refText: '@file:`/work/q4.xlsx`'
}

async function renderSubmit() {
  const requests: string[] = []
  const sent: Record<string, Record<string, unknown> | undefined> = {}

  const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    requests.push(method)
    sent[method] = params

    return (method === 'file.attach' ? { attached: true, ref_text: '@file:attachments/q4.xlsx' } : {}) as T
  }

  let handle: HarnessHandle | null = null
  await actRender(
    <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
  )

  return { handle: handle!, requests, sent }
}

describe('a queued row with a Library chip', () => {
  beforeEach(() => {
    stat.mockReset()
    clearNotifications()
  })

  afterEach(() => {
    cleanup()
    $connection.set(null)
    $sessions.set([])
    clearNotifications()
  })

  it('drains from the local queue only after the owner says the file is unchanged', async () => {
    const { handle, requests, sent } = await renderSubmit()

    stat.mockResolvedValueOnce({ stamp: 'v2' })
    expect(await handle.submitText('look', { attachments: [chip], fromQueue: true })).toBe(false)
    expect(requests).not.toContain('prompt.submit')

    // Unchanged: the bytes come through the source chat and the staged copy is what is sent.
    stat.mockImplementation(async (endpoint: string) => (endpoint === 'stat' ? { stamp: 'v1' } : { dataUrl: BYTES }))
    await handle.submitText('look', { attachments: [chip], fromQueue: true })
    expect(stat).toHaveBeenCalledWith('read-data-url', '/work/q4.xlsx', {
      owner: chip.libraryRevision!.owner,
      sessionId: 'older-chat'
    })
    expect(sent['file.attach']).toMatchObject({ data_url: BYTES, name: 'q4.xlsx' })
    expect(sent['prompt.submit']?.text).toContain('@file:attachments/q4.xlsx')
    expect(sent['prompt.submit']?.text).not.toContain('/work/q4.xlsx')
  })

  it("is checked against the owner of the chat it is sent to, not the main view's", async () => {
    $sessions.set([{ id: 'split-chat', profile: 'work' }] as never)
    const { handle, requests } = await renderSubmit()
    const work = {
      ...chip,
      libraryRevision: { ...chip.libraryRevision!, owner: { connectionId: 'local', profile: 'work' } }
    }
    const options = { fromQueue: true, sessionId: 'split-runtime', storedSessionId: 'split-chat' }

    // The split's own file reaches its recheck; the main view's profile does not get into the split.
    stat.mockResolvedValueOnce({ stamp: 'v2' })
    expect(await handle.submitText('look', { ...options, attachments: [work] })).toBe(false)
    expect(stat).toHaveBeenCalledTimes(1)
    expect(await handle.submitText('look', { ...options, attachments: [chip] })).toBe(false)
    expect(stat).toHaveBeenCalledTimes(1)
    expect(requests).not.toContain('prompt.submit')
  })

  it('is refused before the owner admits it to its queue', async () => {
    // A native-dial window: the owner holds the queue, and a drain is admitted behind work.
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    const { handle, requests } = await renderSubmit()

    expect(await handle.submitText('look', { attachments: [chip], fromQueue: true })).toBe(false)
    expect(stat).not.toHaveBeenCalled()
    expect(requests).not.toContain('prompt.submit')
    expect($notifications.get().map(n => n.message)).toEqual([expect.stringContaining('q4.xlsx')])
  })
})
