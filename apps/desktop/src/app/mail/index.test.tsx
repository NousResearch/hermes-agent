import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', () => ({
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

import { MailView } from './index'

describe('MailView', () => {
  beforeEach(() => {
    requestGatewayForAgent.mockReset()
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
          inboxes: [{ address: 'alex-agent@agentmail.to', inboxId: 'alex-agent@agentmail.to', outboundMode: 'draft_first' }]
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
              drafts: [{ draftId: 'd-1', preview: 'Hello there', subject: 'Follow up', to: ['sam@example.com'] }],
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
          inboxes: [{ address: 'alex@agentmail.to', drafts: [], inboxId: 'alex@agentmail.to', outboundMode: 'draft_first' }]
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
        { action: { draftId: 'd-1', inboxId: 'alex@agentmail.to', kind: 'approve' } },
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
})
