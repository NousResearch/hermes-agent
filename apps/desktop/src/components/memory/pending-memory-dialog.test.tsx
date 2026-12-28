// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type * as HermesApi from '@/hermes'
import { approvePendingMemoryWrite, discardPendingMemoryWrite, getPendingMemoryWrites } from '@/hermes'
import type * as MemoryStatusModule from '@/store/memory-status'
import { refreshMemoryStatus } from '@/store/memory-status'
import { $pendingMemoryDialog, closePendingMemoryDialog, openPendingMemoryDialog } from '@/store/pending-memory'
import type { PendingMemoryItem, PendingMemoryOperation, PendingMemoryResponse } from '@/types/hermes'

import { PendingMemoryDialog, splitHighlightedSpan } from './pending-memory-dialog'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  approvePendingMemoryWrite: vi.fn(),
  discardPendingMemoryWrite: vi.fn(),
  getPendingMemoryWrites: vi.fn()
}))

vi.mock('@/store/memory-status', async importOriginal => ({
  ...(await importOriginal<typeof MemoryStatusModule>()),
  refreshMemoryStatus: vi.fn()
}))

const operation = (overrides: Partial<PendingMemoryOperation> = {}): PendingMemoryOperation => ({
  action: 'patch',
  target: 'memory',
  before: 'Coffee: oat milk',
  after: 'Coffee: whole milk',
  old_text: 'oat milk',
  new_text: 'whole milk',
  pinned: true,
  stale: false,
  ...overrides
})

const item = (overrides: Partial<PendingMemoryItem> = {}): PendingMemoryItem => ({
  id: '2d143d90',
  origin: 'background_review',
  target: 'memory',
  action: 'batch',
  created_at: 1_735_080_000,
  summary: 'App preferred milk',
  stale: false,
  unpinned: false,
  operations: [operation()],
  ...overrides
})

const queue = (items: PendingMemoryItem[], writeApproval = true): PendingMemoryResponse => ({
  items,
  write_approval: writeApproval
})

const renderOpen = (data?: PendingMemoryResponse) => {
  openPendingMemoryDialog(undefined, data)

  return render(<PendingMemoryDialog />)
}

/** `renderOpen` opens from the ambient scope, which the store freezes at open. */
const frozenScope = { connectionId: null, profile: null }

afterEach(() => {
  cleanup()
  closePendingMemoryDialog()
  $pendingMemoryDialog.set({ nonce: 0, open: false })
  vi.clearAllMocks()
})

beforeEach(() => {
  $apiRequestScope.set({ connectionId: null, profile: null })
  vi.mocked(approvePendingMemoryWrite).mockResolvedValue({
    applied: 1,
    failed: [],
    ok: true,
    remaining: 0,
    warnings: []
  })
  vi.mocked(discardPendingMemoryWrite).mockResolvedValue({ discarded: 1, ok: true, remaining: 0 })
})

describe('splitHighlightedSpan', () => {
  it('marks the changed span inside the whole entry', () => {
    expect(splitHighlightedSpan('Coffee: oat milk', 'oat milk')).toEqual([
      { match: false, text: 'Coffee: ' },
      { match: true, text: 'oat milk' }
    ])
  })

  it('leaves text whole when the span is absent, emptied, or missing', () => {
    expect(splitHighlightedSpan('whole entry', 'not there')).toEqual([{ match: false, text: 'whole entry' }])
    expect(splitHighlightedSpan('whole entry', '')).toEqual([{ match: false, text: 'whole entry' }])
    expect(splitHighlightedSpan(null, 'span')).toEqual([{ match: false, text: '' }])
  })
})

describe('pending memory dialog', () => {
  it('shows the loader while the queue is read, then the empty state', async () => {
    const read = Promise.withResolvers<PendingMemoryResponse>()
    vi.mocked(getPendingMemoryWrites).mockReturnValue(read.promise)

    renderOpen()

    expect(screen.getByText('Loading pending memory changes…')).toBeTruthy()

    read.resolve(queue([]))

    expect(await screen.findByText('No pending memory changes')).toBeTruthy()
  })

  it('paints pre-fetched data without a second read', () => {
    const data = queue([item({ id: 'aaaaaaaa' })])

    renderOpen(data)

    expect(getPendingMemoryWrites).not.toHaveBeenCalled()
    expect(screen.getByText('Background review')).toBeTruthy()
    expect(screen.getByText('Agent memory (MEMORY.md)')).toBeTruthy()
  })

  it('renders add, patch, replace, and remove as before/after blocks with the changed span highlighted', () => {
    const data = queue([
      item({
        id: 'aaaaaaaa',
        operations: [
          operation({ action: 'add', before: null, after: 'Prefers tea', old_text: null, new_text: 'Prefers tea' })
        ]
      }),
      item({ id: 'bbbbbbbb' }),
      item({
        id: 'cccccccc',
        operations: [
          operation({
            action: 'replace',
            before: 'Old coffee note',
            after: 'New coffee note',
            old_text: null,
            new_text: null
          })
        ]
      }),
      item({
        id: 'dddddddd',
        operations: [
          operation({ action: 'remove', before: 'Forgotten note', after: null, old_text: 'Forgotten', new_text: null })
        ]
      })
    ])

    renderOpen(data)

    const add = screen.getByTestId('pending-memory-item-aaaaaaaa')
    expect(within(add).queryByTestId('pending-memory-diff-remove')).toBeNull()
    expect(within(add).getByTestId('pending-memory-diff-add').textContent).toContain('Prefers tea')
    expect(add.querySelector('[data-highlight="true"]')).toBeNull()

    const patch = screen.getByTestId('pending-memory-item-bbbbbbbb')
    expect(within(patch).getByTestId('pending-memory-diff-remove').textContent).toContain('Coffee: oat milk')
    expect(within(patch).getByTestId('pending-memory-diff-add').textContent).toContain('Coffee: whole milk')
    expect(within(patch).getAllByTestId('pending-memory-diff-remove')[0]).toBeTruthy()
    expect(within(patch).getByText('oat milk').getAttribute('data-highlight')).toBe('true')
    expect(within(patch).getByText('whole milk').getAttribute('data-highlight')).toBe('true')

    const replace = screen.getByTestId('pending-memory-item-cccccccc')
    expect(within(replace).getByTestId('pending-memory-diff-remove').textContent).toContain('Old coffee note')
    expect(within(replace).getByTestId('pending-memory-diff-add').textContent).toContain('New coffee note')

    const remove = screen.getByTestId('pending-memory-item-dddddddd')
    expect(within(remove).getByTestId('pending-memory-diff-remove').textContent).toContain('Forgotten note')
    expect(within(remove).queryByTestId('pending-memory-diff-add')).toBeNull()
    // A remove deletes the whole entry — never strike through only the `old_text` locator substring.
    expect(remove.querySelector('[data-highlight="true"]')).toBeNull()
  })

  it('highlights a repeated edited word at its offset, not the first occurrence', () => {
    renderOpen(
      queue([
        item({
          id: 'aaaaaaaa',
          operations: [
            operation({
              action: 'patch',
              before: 'Tea: whole milk; Coffee: oat milk',
              after: 'Tea: whole milk; Coffee: whole milk',
              old_text: 'oat milk',
              new_text: 'whole milk'
            })
          ]
        })
      ])
    )

    expect(screen.getByTestId('pending-memory-diff-remove').querySelector('[data-highlight="true"]')?.textContent).toBe(
      'oat milk'
    )

    const after = screen.getByTestId('pending-memory-diff-add')
    const marks = after.querySelectorAll('[data-highlight="true"]')

    expect(marks).toHaveLength(1)
    expect(marks[0].textContent).toBe('whole milk')
    // The FIRST "whole milk" (at Tea) stays unmarked; only Coffee's is changed.
    expect(marks[0].previousSibling?.textContent).toBe('Tea: whole milk; Coffee: ')
    expect(after.querySelector('p')?.textContent).toBe('Tea: whole milk; Coffee: whole milk')
  })

  it('labels add, edit, and remove with their badges', () => {
    renderOpen(
      queue([
        item({ id: 'aaaaaaaa', operations: [operation({ action: 'add', before: null, after: 'A' })] }),
        item({ id: 'bbbbbbbb' }),
        item({ id: 'cccccccc', operations: [operation({ action: 'remove', before: 'C', after: null })] })
      ])
    )

    expect(within(screen.getByTestId('pending-memory-item-aaaaaaaa')).getByText('Add')).toBeTruthy()
    expect(within(screen.getByTestId('pending-memory-item-bbbbbbbb')).getByText('Edit')).toBeTruthy()
    expect(within(screen.getByTestId('pending-memory-item-cccccccc')).getByText('Remove')).toBeTruthy()
  })

  it('disables Approve for a stale or unpinned change while Discard stays available', () => {
    renderOpen(queue([item({ id: 'aaaaaaaa', stale: true }), item({ id: 'bbbbbbbb', unpinned: true })]))

    const stale = screen.getByTestId('pending-memory-item-aaaaaaaa')
    expect(within(stale).getByText('Out of date')).toBeTruthy()
    expect(within(stale).getByRole('button', { name: 'Approve' }).hasAttribute('disabled')).toBe(true)
    const staleDiscard = within(stale).getByRole('button', { name: 'Discard' })
    expect(staleDiscard.hasAttribute('disabled')).toBe(false)
    expect(staleDiscard.getAttribute('data-variant')).toBe('secondary')

    const unpinned = screen.getByTestId('pending-memory-item-bbbbbbbb')
    expect(within(unpinned).getByText('Cannot verify')).toBeTruthy()
    expect(within(unpinned).getByRole('button', { name: 'Approve' }).hasAttribute('disabled')).toBe(true)
    expect(within(unpinned).getByRole('button', { name: 'Discard' }).hasAttribute('disabled')).toBe(false)
  })

  it('approves one change, refreshes the memory status, and drops it from the list', async () => {
    renderOpen(queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb' })]))
    vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue([item({ id: 'bbbbbbbb' })]))

    fireEvent.click(within(screen.getByTestId('pending-memory-item-aaaaaaaa')).getByRole('button', { name: 'Approve' }))

    await waitFor(() => expect(approvePendingMemoryWrite).toHaveBeenCalledWith('aaaaaaaa', frozenScope, undefined))
    expect(refreshMemoryStatus).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByTestId('pending-memory-item-aaaaaaaa')).toBeNull())
    expect(screen.getByTestId('pending-memory-item-bbbbbbbb')).toBeTruthy()
    expect(getPendingMemoryWrites).toHaveBeenCalledWith(frozenScope)
  })

  it('discards one change, refreshes the memory status, and drops it from the list', async () => {
    renderOpen(queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb' })]))
    vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue([item({ id: 'aaaaaaaa' })]))

    fireEvent.click(within(screen.getByTestId('pending-memory-item-bbbbbbbb')).getByRole('button', { name: 'Discard' }))

    await waitFor(() => expect(discardPendingMemoryWrite).toHaveBeenCalledWith('bbbbbbbb', frozenScope, undefined))
    expect(refreshMemoryStatus).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByTestId('pending-memory-item-bbbbbbbb')).toBeNull())
    expect(getPendingMemoryWrites).toHaveBeenCalledWith(frozenScope)
  })

  it('offers Discard all and Approve all with more than one change and applies exactly them', async () => {
    renderOpen(queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb' })]))
    vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue([]))

    vi.mocked(approvePendingMemoryWrite).mockResolvedValue({
      applied: 2,
      failed: [],
      ok: true,
      remaining: 0,
      warnings: []
    })
    fireEvent.click(screen.getByRole('button', { name: 'Approve all' }))

    await waitFor(() =>
      expect(approvePendingMemoryWrite).toHaveBeenCalledWith('all', frozenScope, ['aaaaaaaa', 'bbbbbbbb'])
    )
    expect(refreshMemoryStatus).toHaveBeenCalledTimes(1)
    expect(await screen.findByText('No pending memory changes')).toBeTruthy()
  })

  it('approves only the ids it showed as approvable and reloads flags plus newly staged work', async () => {
    const unpinned = item({ id: 'cccccccc', unpinned: true })
    renderOpen(queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb' }), unpinned]))
    vi.mocked(getPendingMemoryWrites).mockResolvedValue(
      queue([item({ id: 'bbbbbbbb', stale: true }), unpinned, item({ id: 'eeeeeeee' })])
    )

    fireEvent.click(screen.getByRole('button', { name: 'Approve all' }))

    await waitFor(() =>
      expect(approvePendingMemoryWrite).toHaveBeenCalledWith('all', frozenScope, ['aaaaaaaa', 'bbbbbbbb'])
    )
    await waitFor(() => expect(getPendingMemoryWrites).toHaveBeenCalledWith(frozenScope))

    const survivor = await screen.findByTestId('pending-memory-item-bbbbbbbb')
    expect(within(survivor).getByText('Out of date')).toBeTruthy()
    expect(await screen.findByTestId('pending-memory-item-eeeeeeee')).toBeTruthy()
    expect(screen.queryByTestId('pending-memory-item-aaaaaaaa')).toBeNull()
  })

  it('discards exactly the rows it displayed and reloads to surface newly staged work', async () => {
    renderOpen(queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb' })]))
    vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue([item({ id: 'cccccccc' })]))

    fireEvent.click(screen.getByRole('button', { name: 'Discard all' }))

    await waitFor(() =>
      expect(discardPendingMemoryWrite).toHaveBeenCalledWith('all', frozenScope, ['aaaaaaaa', 'bbbbbbbb'])
    )
    expect(await screen.findByTestId('pending-memory-item-cccccccc')).toBeTruthy()
    expect(getPendingMemoryWrites).toHaveBeenCalledWith(frozenScope)
  })

  it('keeps a change the server refused and explains the partial failure', async () => {
    renderOpen(queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb' })]))
    vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue([item({ id: 'bbbbbbbb' })]))

    vi.mocked(approvePendingMemoryWrite).mockResolvedValue({
      applied: 1,
      failed: [{ error: 'stale', id: 'bbbbbbbb' }],
      ok: false,
      remaining: 1,
      warnings: []
    })
    fireEvent.click(screen.getByRole('button', { name: 'Approve all' }))

    await waitFor(() =>
      expect(approvePendingMemoryWrite).toHaveBeenCalledWith('all', frozenScope, ['aaaaaaaa', 'bbbbbbbb'])
    )

    await waitFor(() => expect(screen.queryByTestId('pending-memory-item-aaaaaaaa')).toBeNull())
    expect(screen.getByTestId('pending-memory-item-bbbbbbbb')).toBeTruthy()
    expect(screen.getByRole('alert').textContent).toContain('1 change could not be applied')
  })

  it('keeps skipped stale rows visible when Approve all finishes and the follow-up reload fails', async () => {
    const frozenScope = { connectionId: null, profile: null }
    const data = queue([item({ id: 'aaaaaaaa' }), item({ id: 'bbbbbbbb', stale: true })])
    vi.mocked(approvePendingMemoryWrite).mockResolvedValue({
      ok: true,
      applied: 1,
      failed: [],
      warnings: [],
      remaining: 1
    })
    vi.mocked(getPendingMemoryWrites).mockRejectedValueOnce(new Error('temporary reload failure'))

    renderOpen(data)
    fireEvent.click(screen.getByRole('button', { name: 'Approve all' }))

    await waitFor(() => expect(approvePendingMemoryWrite).toHaveBeenCalledWith('all', frozenScope, ['aaaaaaaa']))
    await waitFor(() => expect(screen.queryByTestId('pending-memory-item-aaaaaaaa')).toBeNull())
    expect(screen.getByTestId('pending-memory-item-bbbbbbbb')).toBeTruthy()
  })

  it('keeps a row and shows the error banner when discard reports a failure', async () => {
    const data = queue([item({ id: 'aaaaaaaa' })])
    vi.mocked(discardPendingMemoryWrite).mockResolvedValue({
      ok: false,
      discarded: 0,
      failed: [{ id: 'aaaaaaaa', error: 'Could not discard pending memory write.' }],
      remaining: 1
    })
    vi.mocked(getPendingMemoryWrites).mockRejectedValueOnce(new Error('reload skipped'))

    renderOpen(data)
    fireEvent.click(screen.getByRole('button', { name: 'Discard' }))

    expect(await screen.findByRole('alert')).toHaveProperty(
      'textContent',
      expect.stringContaining('Could not discard pending memory write.')
    )
    expect(screen.getByTestId('pending-memory-item-aaaaaaaa')).toBeTruthy()
  })

  it('shows a read failure in the dialog banner and offers a retry', async () => {
    vi.mocked(getPendingMemoryWrites).mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce(queue([]))

    renderOpen()

    expect(await screen.findByRole('alert')).toHaveProperty('textContent', expect.stringContaining('offline'))

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText('No pending memory changes')).toBeTruthy()
    expect(getPendingMemoryWrites).toHaveBeenCalledTimes(2)
  })

  it('shows the approval gate state in the footer', () => {
    renderOpen(queue([], false))

    expect(screen.getByText('Approval gate: Off')).toBeTruthy()
  })
})
