import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async () => {
  const { en } = await import('@/i18n/en')
  const { CopyButton } = await import('@/components/ui/copy-button')
  const { TooltipProvider } = await import('@/components/ui/tooltip')
  const { relativeTime } = await import('@/lib/time')

  return {
    ...await (await import('./group-test-utils')).pluginSdkMock({}),
    CopyButton: (props: ComponentProps<typeof CopyButton>) => (
      <TooltipProvider>
        <CopyButton {...props} />
      </TooltipProvider>
    ),
    MessageTextContent: ({ text }: { text: string }) => <div data-testid="message-text">{text}</div>,
    relativeTime,
    useI18n: () => ({ locale: 'en', t: en }),
    Button: (props: ComponentProps<'button'>) => <button {...props} />,
    Codicon: () => <span />,
    Tip: ({ children, label }: { children: ReactNode; label?: string }) => <span data-tip={label}>{children}</span>
  }
})

vi.mock('./canonical-group-labels', async () => {
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')

  return { useCanonicalGroupLabels: () => ({ ...CANONICAL_GROUP_LOCALES.en, download: 'Download' }) }
})

import { CanonicalGroupHistory } from './canonical-group-history'

const binding = { connectionId: 'local', profile: 'reviewer', roomId: 'room-one' }

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('renders exact date/time, Reply, and CopyButton in the message footer and copies raw markdown', async () => {
  const writeText = vi.fn().mockResolvedValue(undefined)
  vi.stubGlobal('navigator', { clipboard: { writeText } })

  const onReply = vi.fn()
  const members = [{ member_id: 'apollo', profile: 'apollo', handle: 'apollo', display_name: 'Apollo' }]

  const events = [
    {
      seq: 1,
      kind: 'message.user',
      actor: { kind: 'user', id: 'desktop' },
      created_at: 1792152000,
      payload: { text: '@apollo summarize **this**' }
    },
    {
      seq: 2,
      kind: 'message.member',
      actor: { kind: 'member', id: 'apollo', display_name: 'Apollo' },
      created_at: 1792152060,
      payload: { text: '## Summary\n\n- **Done**', thread_id: 'thread-1' }
    }
  ]

  const { container } = render(
    <CanonicalGroupHistory binding={binding} events={events} members={members} onReply={onReply} />
  )

  const rows = container.querySelectorAll('[data-room-message]')
  expect(rows).toHaveLength(2)

  const userFooter = rows[0].querySelector('[data-slot="room-msg-actions"]') as HTMLElement
  const memberFooter = rows[1].querySelector('[data-slot="room-msg-actions"]') as HTMLElement
  expect(userFooter).toBeTruthy()
  expect(memberFooter).toBeTruthy()

  // Timestamp <time> and action buttons live in the footer, not duplicated in the header.
  expect(rows[0].querySelectorAll('time')).toHaveLength(1)
  expect(rows[1].querySelectorAll('time')).toHaveLength(1)
  expect(userFooter.querySelector('time')?.getAttribute('dateTime')).toBe(new Date(1792152000 * 1000).toISOString())
  expect(memberFooter.querySelector('time')?.getAttribute('dateTime')).toBe(new Date(1792152060 * 1000).toISOString())
  expect(userFooter.querySelector('time')?.textContent).toBeTruthy()
  expect(memberFooter.querySelector('time')?.textContent).toBeTruthy()

  const userCopy = within(userFooter).getByRole('button', { name: 'Copy' })
  const memberCopy = within(memberFooter).getByRole('button', { name: 'Copy' })
  const memberReply = within(memberFooter).getByRole('button', { name: 'Reply to Apollo' })

  expect(within(rows[0] as HTMLElement).getAllByRole('button', { name: 'Copy' })).toHaveLength(1)
  expect(within(rows[1] as HTMLElement).getAllByRole('button', { name: 'Copy' })).toHaveLength(1)
  expect(within(rows[1] as HTMLElement).getAllByRole('button', { name: 'Reply to Apollo' })).toHaveLength(1)

  fireEvent.click(memberCopy)
  await waitFor(() => expect(writeText).toHaveBeenCalledWith('## Summary\n\n- **Done**'))

  fireEvent.click(userCopy)
  await waitFor(() => expect(writeText).toHaveBeenCalledWith('@apollo summarize **this**'))

  fireEvent.click(memberReply)
  expect(onReply).toHaveBeenCalledWith(members[0], '## Summary\n\n- **Done**', 'thread-1', 'Apollo')
})

it('omits CopyButton on whitespace-only and attachment-only messages', () => {
  const events = [
    {
      seq: 1,
      kind: 'message.user',
      actor: { kind: 'user', id: 'desktop' },
      payload: { text: '   \n\t  ' }
    },
    {
      seq: 2,
      room_id: binding.roomId,
      event_id: 'file-event',
      kind: 'message.member',
      actor: { kind: 'member', id: 'apollo' },
      payload: {
        attachments: [{ attachment_id: 'att_00000000000000000000000000000001', kind: 'file', name: 'notes.txt', mime: 'text/plain' }]
      }
    },
    {
      seq: 3,
      kind: 'message.member',
      actor: { kind: 'member', id: 'apollo' },
      payload: { content: 'Legacy content field' }
    }
  ]

  render(<CanonicalGroupHistory binding={binding} events={events} members={[]} />)

  expect(screen.getAllByRole('button', { name: 'Copy' })).toHaveLength(1)
})
