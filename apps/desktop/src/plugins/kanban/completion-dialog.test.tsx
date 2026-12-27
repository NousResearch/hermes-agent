import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { CompletionSummaryDialog, needsCompletionSummary, useCompletionSummary } from './completion-dialog'

afterEach(cleanup)

// Minimal consumer that mirrors how the drawer/board wire the hook: a trigger
// that calls requestMove(status, 'blocked') plus the rendered dialog.
function MoveHarness({
  dispatch,
  status = 'done'
}: {
  dispatch: (vars: { result?: string; status: string; summary?: string }) => void
  status?: string
}) {
  const completion = useCompletionSummary(dispatch)

  return (
    <>
      <button onClick={() => completion.requestMove(status, 'blocked')} type="button">
        move
      </button>
      {completion.dialog}
    </>
  )
}

describe('needsCompletionSummary', () => {
  it('requires a summary for done from a non-review status', () => {
    expect(needsCompletionSummary('done', 'ready')).toBe(true)
    expect(needsCompletionSummary('done', 'todo')).toBe(true)
    expect(needsCompletionSummary('done', 'blocked')).toBe(true)
  })

  it('exempts review -> done (human approval) and non-done moves', () => {
    expect(needsCompletionSummary('done', 'review')).toBe(false)
    expect(needsCompletionSummary('ready', 'todo')).toBe(false)
    expect(needsCompletionSummary('blocked', 'running')).toBe(false)
  })
})

describe('CompletionSummaryDialog', () => {
  it('keeps Complete disabled until a non-empty summary is typed', () => {
    const onConfirm = vi.fn()
    render(<CompletionSummaryDialog count={1} onCancel={vi.fn()} onConfirm={onConfirm} />)

    const complete = screen.getByRole('button', { name: 'Complete' }) as HTMLButtonElement
    expect(complete.disabled).toBe(true)

    // Whitespace is not evidence.
    fireEvent.change(screen.getByRole('textbox'), { target: { value: '   ' } })
    expect(complete.disabled).toBe(true)
    fireEvent.click(complete)
    expect(onConfirm).not.toHaveBeenCalled()
  })

  it('forwards the trimmed summary on confirm', () => {
    const onConfirm = vi.fn()
    render(<CompletionSummaryDialog count={1} onCancel={vi.fn()} onConfirm={onConfirm} />)

    fireEvent.change(screen.getByRole('textbox'), { target: { value: '  shipped the fix  ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Complete' }))
    expect(onConfirm).toHaveBeenCalledWith('shipped the fix')
  })

  it('confirms on Cmd/Ctrl+Enter', () => {
    const onConfirm = vi.fn()
    render(<CompletionSummaryDialog count={1} onCancel={vi.fn()} onConfirm={onConfirm} />)

    const box = screen.getByRole('textbox')
    fireEvent.change(box, { target: { value: 'done via keyboard' } })
    fireEvent.keyDown(box, { ctrlKey: true, key: 'Enter' })
    expect(onConfirm).toHaveBeenCalledWith('done via keyboard')
  })

  it('cancels without confirming', () => {
    const onCancel = vi.fn()
    const onConfirm = vi.fn()
    render(<CompletionSummaryDialog count={1} onCancel={onCancel} onConfirm={onConfirm} />)

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onCancel).toHaveBeenCalledTimes(1)
    expect(onConfirm).not.toHaveBeenCalled()
  })

  it('reflects a bulk count in its copy', () => {
    render(<CompletionSummaryDialog count={3} onCancel={vi.fn()} onConfirm={vi.fn()} />)
    expect(screen.getByText(/3 tasks/)).toBeTruthy()
  })
})

// Regression for #152108: a Blocked card with a visible "Latest summary" (from
// the stalled run) moved to Done in the drawer. The human's result must be
// collected fresh — the stale run summary is NOT reused — and submitting saves
// it and moves straight to Done, while cancelling leaves the card blocked.
describe('useCompletionSummary (blocked -> done)', () => {
  it('prompts with an empty box and does not copy the blocked run summary', () => {
    const dispatch = vi.fn()
    render(<MoveHarness dispatch={dispatch} />)

    expect(screen.queryByRole('textbox')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'move' }))

    expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('')
    expect(dispatch).not.toHaveBeenCalled()
  })

  it('saves the fresh result and moves straight to done on confirm', () => {
    const dispatch = vi.fn()
    render(<MoveHarness dispatch={dispatch} />)

    fireEvent.click(screen.getByRole('button', { name: 'move' }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'finished by hand after the block' } })
    fireEvent.click(screen.getByRole('button', { name: 'Complete' }))

    expect(dispatch).toHaveBeenCalledWith({
      result: 'finished by hand after the block',
      status: 'done',
      summary: 'finished by hand after the block'
    })
  })

  it('leaves the card blocked when cancelled', () => {
    const dispatch = vi.fn()
    render(<MoveHarness dispatch={dispatch} />)

    fireEvent.click(screen.getByRole('button', { name: 'move' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    expect(dispatch).not.toHaveBeenCalled()
    expect(screen.queryByRole('textbox')).toBeNull()
  })

  it('dispatches a non-done move straight through with no dialog', () => {
    const dispatch = vi.fn()
    render(<MoveHarness dispatch={dispatch} status="ready" />)

    fireEvent.click(screen.getByRole('button', { name: 'move' }))

    expect(dispatch).toHaveBeenCalledWith({ status: 'ready' })
    expect(screen.queryByRole('textbox')).toBeNull()
  })
})
