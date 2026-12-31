import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { ConfirmDialog } from './confirm-dialog'

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

describe('ConfirmDialog secondary action', () => {
  function renderWithSecondary() {
    const onConfirm = vi.fn()
    const onClose = vi.fn()
    const onSecondary = vi.fn()

    render(
      <ConfirmDialog
        onClose={onClose}
        onConfirm={onConfirm}
        open
        secondaryAction={{ label: 'Remove from sidebar', onClick: onSecondary }}
        title="Remove worktree?"
      />
    )

    return { onClose, onConfirm, onSecondary }
  }

  it('runs the secondary action and closes without confirming', async () => {
    const { onClose, onConfirm, onSecondary } = renderWithSecondary()

    fireEvent.click(await screen.findByRole('button', { name: 'Remove from sidebar' }))

    expect(onSecondary).toHaveBeenCalledTimes(1)
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onConfirm).not.toHaveBeenCalled()
  })

  it('still opens focused on Confirm, so Enter confirms rather than picking the secondary', async () => {
    const { onConfirm, onSecondary } = renderWithSecondary()

    const confirm = await screen.findByRole('button', { name: 'Confirm' })
    await waitFor(() => expect(window.document.activeElement).toBe(confirm))
    expect(fireEvent.keyDown(confirm, { key: 'Enter' })).toBe(true)
    expect(onConfirm).not.toHaveBeenCalled()
    fireEvent.click(confirm)
    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1))
    expect(onSecondary).not.toHaveBeenCalled()
  })
})

describe('ConfirmDialog destructive confirm', () => {
  function renderDestructive() {
    const onConfirm = vi.fn()

    render(
      <ConfirmDialog
        confirmLabel="Delete"
        destructive
        onClose={vi.fn()}
        onConfirm={onConfirm}
        open
        title="Delete session?"
      />
    )

    return { onConfirm }
  }

  it('opens on Cancel in the redesign, so a stray Enter never destroys', async () => {
    const { onConfirm } = renderDestructive()
    const cancel = await screen.findByRole('button', { name: 'Cancel' })

    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    await waitFor(() => expect(document.activeElement).toBe(cancel))
    fireEvent.keyDown(cancel, { key: 'Enter' })

    expect(onConfirm).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: 'Close' })).toBeNull()
  })

  it('keeps classic opening on the destructive action, with its corner close', async () => {
    act(() => $shellChoice.set(false))
    const { onConfirm } = renderDestructive()
    const confirm = await screen.findByRole('button', { name: 'Delete' })

    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    await waitFor(() => expect(document.activeElement).toBe(confirm))
    expect(fireEvent.keyDown(confirm, { key: 'Enter' })).toBe(true)
    expect(onConfirm).not.toHaveBeenCalled()
    fireEvent.click(confirm)

    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1))
    expect(screen.getAllByRole('button', { name: 'Close' }).length).toBeGreaterThan(0)
  })
})

describe('ConfirmDialog keyboard ownership', () => {
  it.each([true, false])('isolates portal keys without swallowing native activation (redesign: %s)', async portal => {
    act(() => $shellChoice.set(portal))
    const outer = vi.fn()
    const confirm = vi.fn()
    const close = vi.fn()
    render(
      <div onKeyDown={outer} role="presentation">
        <ConfirmDialog destructive onClose={close} onConfirm={confirm} open title="Delete?" />
      </div>
    )
    const cancel = await screen.findByRole('button', { name: 'Cancel' })
    cancel.focus()
    for (const key of ['Enter', ' ']) {
      expect(fireEvent.keyDown(cancel, { key })).toBe(true)
    }
    expect(outer).not.toHaveBeenCalled()
    expect(confirm).not.toHaveBeenCalled()
    fireEvent.click(cancel)
    expect(close).toHaveBeenCalledTimes(1)
  })

  it('honors explicit safeDefault even for a non-destructive classic dialog', async () => {
    act(() => $shellChoice.set(false))
    render(<ConfirmDialog onClose={vi.fn()} onConfirm={vi.fn()} open safeDefault title="Continue?" />)
    const cancel = await screen.findByRole('button', { name: 'Cancel' })
    await waitFor(() => expect(window.document.activeElement).toBe(cancel))
  })

  it('does not confirm from an input or from a focused Confirm keydown before native click', async () => {
    const onConfirm = vi.fn()
    render(
      <ConfirmDialog onClose={vi.fn()} onConfirm={onConfirm} open title="Confirm?">
        <input aria-label="Reason" />
      </ConfirmDialog>
    )

    const input = await screen.findByRole('textbox', { name: 'Reason' })
    input.focus()
    fireEvent.keyDown(input, { key: 'Enter' })
    fireEvent.keyDown(input, { key: ' ' })
    expect(onConfirm).not.toHaveBeenCalled()

    const confirm = screen.getByRole('button', { name: 'Confirm' })
    confirm.focus()
    fireEvent.keyDown(confirm, { key: 'Enter' })
    expect(onConfirm).not.toHaveBeenCalled()
    fireEvent.click(confirm)
    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(1))
  })

  it('announces an async failure once and allows a retry', async () => {
    const onConfirm = vi.fn().mockRejectedValueOnce(new Error('Could not delete')).mockResolvedValueOnce(undefined)
    render(<ConfirmDialog onClose={vi.fn()} onConfirm={onConfirm} open title="Delete worktree?" />)
    fireEvent.click(await screen.findByRole('button', { name: 'Confirm' }))
    expect((await screen.findByRole('alert')).textContent).toContain('Could not delete')
    expect(screen.getAllByRole('alert')).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: 'Confirm' }))
    await waitFor(() => expect(onConfirm).toHaveBeenCalledTimes(2))
  })
})
