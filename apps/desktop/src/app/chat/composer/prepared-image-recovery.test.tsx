import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import * as submissions from '@/app/session/hooks/use-prompt-actions/prepared-submissions'
import { captureSubmissionDestination } from '@/app/session/hooks/use-prompt-actions/submission-destination'
import { noteListedSubmissions } from '@/store/admitted-submissions'

import { PreparedImageRecovery } from './prepared-image-recovery'

const notifyError = vi.hoisted(() => vi.fn())
vi.mock('@/store/notifications', async original => ({ ...(await original<object>()), notifyError }))
// Spyable: an ES module's own exports are not.
vi.mock('@/app/session/hooks/use-prompt-actions/prepared-submissions', async original => ({
  ...(await original<object>())
}))

const { listPreparedImageDrafts, preparedSubmissionKey, writePreparedSubmission } = submissions

// The chat's owner answered: none of these sends arrived.
beforeEach(() => noteListedSubmissions('original', []))
afterEach(() => {
  localStorage.clear()
})

test('reopened composer offers exact image occurrence only for its original destination', async () => {
  const request = vi.fn()
  const destination = captureSubmissionDestination('original', request)
  const attachments = [
    {
      id: 'image',
      occurrenceId: 'occurrence',
      kind: 'image' as const,
      label: 'image.png',
      path: '/cache/images/exact.png',
      mime: 'image/png'
    }
  ]
  const key = preparedSubmissionKey('original', destination, '  retained image  ', attachments)
  await writePreparedSubmission(key, {
    id: 'submission',
    owner: destination.owner,
    text: 'expanded wire',
    attachments,
    params: { session_id: 'original' }
  })
  const restore = vi.fn()
  const view = render(
    <PreparedImageRecovery occupied={false} onRestore={restore} request={request} sessionKey="elsewhere" />
  )
  await waitFor(() => expect(request).not.toHaveBeenCalled())
  expect(screen.queryByRole('button')).toBeNull()
  view.rerender(<PreparedImageRecovery occupied={false} onRestore={restore} request={request} sessionKey="original" />)
  fireEvent.click(await screen.findByRole('button', { name: 'Restore image draft' }))
  expect(restore).toHaveBeenCalledWith('  retained image  ', attachments, 'submission')
  expect(request).not.toHaveBeenCalled()
})

test('recovery never overwrites a newer draft or offers an ambiguous legacy send', async () => {
  const request = vi.fn()
  const destination = captureSubmissionDestination('original', request)
  const attachments = [{ id: 'image', kind: 'image' as const, label: 'image.png' }]

  for (const legacyAttempted of [false, true]) {
    await writePreparedSubmission(
      preparedSubmissionKey('original', destination, String(legacyAttempted), attachments),
      {
        id: String(legacyAttempted),
        owner: destination.owner,
        text: String(legacyAttempted),
        attachments,
        params: {},
        legacyAttempted
      }
    )
  }

  const restore = vi.fn()
  render(<PreparedImageRecovery occupied onRestore={restore} request={request} sessionKey="original" />)
  const button = await screen.findByRole('button', { name: 'Restore image draft' })
  expect(screen.getAllByRole('button')).toHaveLength(2)
  expect((button as HTMLButtonElement).disabled).toBe(true)
  fireEvent.click(button)
  expect(restore).not.toHaveBeenCalled()
})

test('discarding a prepared image draft retires it without restoring the composer', async () => {
  const request = vi.fn()
  const destination = captureSubmissionDestination('original', request)
  const attachments = [
    {
      id: 'image',
      occurrenceId: 'occurrence',
      kind: 'image' as const,
      label: 'image.png',
      path: '/cache/images/exact.png',
      mime: 'image/png'
    }
  ]
  const key = preparedSubmissionKey('original', destination, 'retained image', attachments)
  await writePreparedSubmission(key, {
    id: 'submission',
    owner: destination.owner,
    text: 'retained image',
    attachments,
    params: { session_id: 'original' }
  })
  const restore = vi.fn()
  const view = render(<PreparedImageRecovery occupied onRestore={restore} request={request} sessionKey="original" />)

  const discard = await screen.findByRole('button', { name: 'Discard' })
  expect((discard as HTMLButtonElement).disabled).toBe(false)
  fireEvent.click(discard)

  await waitFor(() => expect(screen.queryByRole('button', { name: 'Discard' })).toBeNull())
  expect(restore).not.toHaveBeenCalled()
  view.unmount()
  render(<PreparedImageRecovery occupied={false} onRestore={restore} request={request} sessionKey="original" />)
  await waitFor(() => expect(screen.queryByRole('button')).toBeNull())
})

test('a draft whose discard fails keeps its card and leaves the other drafts alone', async () => {
  const request = vi.fn()
  const destination = captureSubmissionDestination('original', request)

  for (const text of ['first', 'second']) {
    const attachments = [{ id: text, kind: 'image' as const, label: `${text}.png` }]
    await writePreparedSubmission(preparedSubmissionKey('original', destination, text, attachments), {
      id: text,
      owner: destination.owner,
      text,
      attachments,
      params: {}
    })
  }

  render(<PreparedImageRecovery occupied onRestore={vi.fn()} request={request} sessionKey="original" />)
  await screen.findByText('first')
  const discard = (text: string) =>
    within(screen.getByText(text).parentElement!).getByRole('button', { name: 'Discard' })

  const retire = vi.spyOn(submissions, 'removePreparedSubmission').mockRejectedValueOnce(new Error('disk full'))
  fireEvent.click(discard('first'))
  await waitFor(() => expect(notifyError).toHaveBeenCalled())
  expect(screen.queryByText('first')).not.toBeNull()

  retire.mockRestore()
  fireEvent.click(discard('first'))
  await waitFor(() => expect(screen.queryByText('first')).toBeNull())
  expect(screen.queryByText('second')).not.toBeNull()
  expect((await listPreparedImageDrafts('original', destination.scopeKey)).map(draft => draft.text)).toEqual(['second'])
})
