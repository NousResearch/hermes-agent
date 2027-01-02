import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', () => ({
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

import { $mailComposeDrafts, $mailScopeMeta } from './scope-store'

import { MailView } from './index'

interface MailAction extends Record<string, unknown> {
  kind: string
}

const UNCERTAIN = /Last send could not be confirmed/
const sendButton = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Send email' })

const showProfile = async (profile: string) => {
  act(() => $apiRequestScope.set({ connectionId: null, profile }))
  expect(await screen.findByText(`${profile}@agentmail.to`)).toBeTruthy()
}

/** Each profile has its own mailbox; `write` answers every action that is not a read. */
function serveMail(write: (action: MailAction) => unknown) {
  const writes: MailAction[] = []
  requestGatewayForAgent.mockImplementation(
    async (_conn: unknown, profile: string, method: string, params: { action?: MailAction }) => {
      const address = `${profile}@agentmail.to`
      if (method === 'hermes_mail.status' || !params.action) {
        return { available: true, view: { inboxes: [{ address, inboxId: address, outboundMode: 'draft_first' }] } }
      }
      if (params.action.kind === 'list_threads') {
        return { available: true, view: { threads: { items: [] } } }
      }
      writes.push(params.action)
      return write(params.action)
    }
  )
  return writes
}

function deferred() {
  let resolve!: (value: unknown) => void
  let reject!: (reason: unknown) => void
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, reject, resolve }
}

async function openCompose() {
  fireEvent.click(screen.getByRole('button', { name: 'Compose & Schedule' }))
  return screen.findByLabelText<HTMLTextAreaElement>('Message')
}

async function composeAndSend() {
  const message = await openCompose()
  fireEvent.change(screen.getByLabelText('To (comma-separated)'), { target: { value: 'friend@example.com' } })
  fireEvent.change(message, { target: { value: 'Only once please' } })
  fireEvent.click(sendButton())
}

const SENT = { available: true, view: {} }
const TIMED_OUT = { available: true, error_code: 'timeout', error_message: 'Could not confirm' }

describe('MailView', () => {
  beforeEach(() => {
    requestGatewayForAgent.mockReset()
    $mailComposeDrafts.set({})
    $mailScopeMeta.set({})
    $apiRequestScope.set({ connectionId: null, profile: 'default' })
  })

  it('renders the permanent handle claim card when no inbox is claimed and submits claim', async () => {
    requestGatewayForAgent
      .mockResolvedValueOnce({
        available: true,
        view: { defaultDomain: 'agentmail.to', inboxes: [] }
      })
      .mockResolvedValueOnce({
        available: true,
        view: {
          defaultDomain: 'agentmail.to',
          inboxes: [
            { address: 'alex-agent@agentmail.to', inboxId: 'alex-agent@agentmail.to', outboundMode: 'draft_first' }
          ]
        }
      })

    render(<MailView />)

    const input = await screen.findByLabelText('Permanent handle')
    expect(screen.getByText('@agentmail.to')).toBeTruthy()
    fireEvent.change(input, { target: { value: 'alex-agent' } })
    fireEvent.click(screen.getByRole('button', { name: 'Claim permanent address' }))

    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenLastCalledWith(
        null,
        'default',
        'hermes_mail.control',
        { action: { kind: 'claim', username: 'alex-agent' } },
        40_000
      )
    })
    expect(await screen.findByText('alex-agent@agentmail.to')).toBeTruthy()
  })

  it('approves pending drafts in-app without leaving Hermes Desktop', async () => {
    requestGatewayForAgent
      .mockResolvedValueOnce({
        available: true,
        view: {
          defaultDomain: 'agentmail.to',
          inboxes: [
            {
              address: 'alex@agentmail.to',
              drafts: [
                {
                  draftId: 'd-1',
                  fingerprint: 'a'.repeat(64),
                  preview: 'Hello there',
                  subject: 'Follow up',
                  to: ['sam@example.com']
                }
              ],
              inboxId: 'alex@agentmail.to',
              outboundMode: 'draft_first'
            }
          ]
        }
      })
      .mockResolvedValueOnce({
        available: true,
        view: { threads: { items: [] } }
      })
      .mockResolvedValueOnce({
        available: true,
        view: {
          defaultDomain: 'agentmail.to',
          inboxes: [
            { address: 'alex@agentmail.to', drafts: [], inboxId: 'alex@agentmail.to', outboundMode: 'draft_first' }
          ]
        }
      })

    render(<MailView />)

    const approvalsTab = await screen.findByRole('button', { name: 'Approvals (1)' })
    fireEvent.click(approvalsTab)
    fireEvent.click(await screen.findByRole('button', { name: 'Approve & send' }))

    await waitFor(() => {
      expect(requestGatewayForAgent).toHaveBeenLastCalledWith(
        null,
        'default',
        'hermes_mail.control',
        { action: { draftId: 'd-1', fingerprint: 'a'.repeat(64), inboxId: 'alex@agentmail.to', kind: 'approve' } },
        40_000
      )
    })
  })

  it('discards out-of-order folder replies so an older Sent reply cannot overwrite Inbox', async () => {
    let resolveSent!: (value: unknown) => void
    let resolveInbox!: (value: unknown) => void
    const sentPromise = new Promise(resolve => {
      resolveSent = resolve
    })
    const inboxPromise = new Promise(resolve => {
      resolveInbox = resolve
    })

    requestGatewayForAgent
      .mockResolvedValueOnce({
        available: true,
        view: {
          defaultDomain: 'agentmail.to',
          inboxes: [{ address: 'alex@agentmail.to', inboxId: 'alex@agentmail.to', outboundMode: 'draft_first' }]
        }
      })
      .mockResolvedValueOnce({ available: true, view: { threads: { items: [] } } })
      .mockReturnValueOnce(sentPromise)
      .mockReturnValueOnce(inboxPromise)

    render(<MailView />)
    await screen.findByText('alex@agentmail.to')

    fireEvent.click(screen.getByRole('button', { name: 'Sent' }))
    fireEvent.click(screen.getByRole('button', { name: 'Inbox' }))

    resolveInbox({
      available: true,
      view: { threads: { items: [{ senders: ['a@b.com'], subject: 'Newest Inbox Thread', threadId: 't-inbox' }] } }
    })
    expect(await screen.findByText('Newest Inbox Thread')).toBeTruthy()

    resolveSent({
      available: true,
      view: { threads: { items: [{ senders: ['me@b.com'], subject: 'Stale Sent Thread', threadId: 't-sent' }] } }
    })
    await waitFor(() => {
      expect(screen.queryByText('Stale Sent Thread')).toBeNull()
      expect(screen.getByText('Newest Inbox Thread')).toBeTruthy()
    })
  })

  it('preserves unsent compose drafts per account across profile switches while isolating mailbox data', async () => {
    requestGatewayForAgent.mockImplementation((_conn: unknown, profile: string, method: string) => {
      if (method === 'hermes_mail.status') {
        return Promise.resolve({
          available: true,
          view: {
            defaultDomain: 'agentmail.to',
            inboxes: [
              { address: `${profile}@agentmail.to`, inboxId: `${profile}@agentmail.to`, outboundMode: 'draft_first' }
            ]
          }
        })
      }
      return Promise.resolve({ available: true, view: { threads: { items: [] } } })
    })

    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Compose & Schedule' }))
    fireEvent.change(await screen.findByLabelText('To (comma-separated)'), { target: { value: 'friend@example.com' } })
    fireEvent.change(screen.getByLabelText('Subject'), { target: { value: 'Important draft' } })
    fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'Do not lose these words' } })

    act(() => {
      $apiRequestScope.set({ connectionId: null, profile: 'work' })
    })
    expect(await screen.findByText('work@agentmail.to')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Compose & Schedule' }))
    expect((await screen.findByLabelText<HTMLInputElement>('To (comma-separated)')).value).toBe('')

    act(() => {
      $apiRequestScope.set({ connectionId: null, profile: 'default' })
    })
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Compose & Schedule' }))
    expect((await screen.findByLabelText<HTMLInputElement>('To (comma-separated)')).value).toBe('friend@example.com')
    expect(screen.getByLabelText<HTMLInputElement>('Subject').value).toBe('Important draft')
    expect(screen.getByLabelText<HTMLTextAreaElement>('Message').value).toBe('Do not lose these words')
  })

  it('keeps Send disabled while a send is in flight across a profile switch, then clears the sent draft', async () => {
    const reply = deferred()
    const writes = serveMail(() => reply.promise)
    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    await composeAndSend()

    await showProfile('work')
    expect((await openCompose()).value).toBe('')
    expect((await openCompose()).disabled).toBe(false)
    await showProfile('default')
    expect((await openCompose()).value).toBe('Only once please')
    expect(sendButton().disabled).toBe(true)

    // The reply lands while the other account is on screen.
    await showProfile('work')
    await act(async () => reply.resolve(SENT))
    await showProfile('default')
    expect((await openCompose()).value).toBe('')
    expect((await openCompose()).disabled).toBe(false)
    expect(writes).toHaveLength(1)
  })

  it('reads the mailbox again when a write from before a remount settles', async () => {
    const reply = deferred()
    serveMail(() => reply.promise)
    const first = render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    await composeAndSend()
    first.unmount()
    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()

    const statusReads = () => requestGatewayForAgent.mock.calls.filter(call => call[2] === 'hermes_mail.status').length
    const before = statusReads()
    await act(async () => reply.resolve(SENT))
    await waitFor(() => expect(statusReads()).toBe(before + 1))
  })

  it.each([
    ['a timeout reply', (reply: ReturnType<typeof deferred>) => reply.resolve(TIMED_OUT)],
    [
      'an unanswered request',
      (reply: ReturnType<typeof deferred>) =>
        reply.reject(new Error('request timed out after 40s: hermes_mail.control'))
    ]
  ])('warns only the account whose send ended in %s while it was off screen', async (_name, settle) => {
    const reply = deferred()
    const answers: unknown[] = [reply.promise, SENT]
    const writes = serveMail(() => answers.shift())
    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    await composeAndSend()
    await showProfile('work')
    await act(async () => settle(reply))
    expect(screen.queryByText(UNCERTAIN)).toBeNull()

    await showProfile('default')
    expect(screen.getByText(UNCERTAIN)).toBeTruthy()
    expect((await openCompose()).value).toBe('Only once please')

    // An unchanged retry is the same message to the Portal; its success resolves the doubt.
    fireEvent.click(sendButton())
    await waitFor(() => expect(writes).toHaveLength(2))
    expect(writes[0]?.idempotencyKey).toBeTruthy()
    expect(writes[1]).toEqual(writes[0])
    await waitFor(() => expect(screen.queryByText(UNCERTAIN)).toBeNull())
    expect((await openCompose()).value).toBe('')
  })

  it('treats a request that never left as a plain failure', async () => {
    serveMail(() => Promise.reject(new Error('gateway not connected')))
    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    await composeAndSend()
    expect(await screen.findByText('gateway not connected')).toBeTruthy()
    expect(screen.queryByText(UNCERTAIN)).toBeNull()
  })

  it.each([
    ['an edit', () => fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'Changed words' } })],
    ['"I checked"', () => fireEvent.click(screen.getByRole('button', { name: 'I checked' }))]
  ])('sends under a new key after %s', async (_name, reset) => {
    const writes = serveMail(() => TIMED_OUT)
    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    await composeAndSend()
    expect(await screen.findByText(UNCERTAIN)).toBeTruthy()
    await waitFor(() => expect(sendButton().disabled).toBe(false))
    reset()
    fireEvent.click(sendButton())
    await waitFor(() => expect(writes).toHaveLength(2))
    expect(writes[1]?.idempotencyKey).not.toBe(writes[0]?.idempotencyKey)
  })

  it('keeps the code entry step for the account whose code was sent while it was off screen', async () => {
    const reply = deferred()
    serveMail(() => reply.promise)
    render(<MailView />)
    expect(await screen.findByText('default@agentmail.to')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Settings & Calendar' }))
    fireEvent.change(await screen.findByPlaceholderText('you@example.com'), { target: { value: 'me@example.com' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send 6-digit code' }))
    await showProfile('work')
    await act(async () => reply.resolve(SENT))
    fireEvent.click(screen.getByRole('button', { name: 'Settings & Calendar' }))
    expect(screen.queryByRole('button', { name: 'Verify code' })).toBeNull()
    await showProfile('default')
    fireEvent.click(screen.getByRole('button', { name: 'Settings & Calendar' }))
    expect(screen.getByRole('button', { name: 'Verify code' })).toBeTruthy()
  })

  it('loads the threads too when Retry recovers a failed first load', async () => {
    requestGatewayForAgent
      .mockRejectedValueOnce(new Error('boom'))
      .mockImplementation(async (_conn: unknown, _profile: string, method: string) =>
        method === 'hermes_mail.status'
          ? { available: true, view: { inboxes: [{ address: 'alex@agentmail.to', inboxId: 'alex@agentmail.to' }] } }
          : { available: true, view: { threads: { items: [{ subject: 'Waiting thread', threadId: 't-1' }] } } }
      )
    render(<MailView />)
    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))
    expect(await screen.findByText('Waiting thread')).toBeTruthy()
  })
})
