// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { correctLearningNode } from '@/hermes'

import { MemoryPhraseCorrection } from './memory-phrase-correction'

vi.mock('@/hermes', () => ({ correctLearningNode: vi.fn() }))

const NOTE = 'Office is in Porto. Badge pickup at the Porto front desk. Parking spot 14.'
const SECOND = NOTE.indexOf('Porto', NOTE.indexOf('Porto') + 1)
const owner = { connectionId: 'conn-a', profile: 'p1' }

function mount(ownerCurrent = () => true) {
  const onCorrected = vi.fn()
  const onOwnerMoved = vi.fn()
  render(
    <MemoryPhraseCorrection
      content={NOTE}
      nodeId="memory:memory:0:abc"
      onCorrected={onCorrected}
      onOwnerMoved={onOwnerMoved}
      owner={owner}
      ownerCurrent={ownerCurrent}
    />
  )

  return { onCorrected, onOwnerMoved }
}

/** Select [start, end) of the saved text the way a drag would leave it. */
function select(start: number, end: number) {
  const text = window.document.querySelector('[data-memory-text]')!.firstChild!
  const range = window.document.createRange()
  range.setStart(text, start)
  range.setEnd(text, end)
  const sel = window.getSelection()!
  sel.removeAllRanges()
  sel.addRange(range)
  act(() => {
    window.document.dispatchEvent(new Event('selectionchange'))
  })
}

afterEach(() => {
  cleanup()
  vi.mocked(correctLearningNode).mockReset()
})

describe('Correct a selected phrase', () => {
  it('corrects only the occurrence selected, shows which copy and a preview, and sends the exact version', async () => {
    vi.mocked(correctLearningNode).mockResolvedValue({
      content: 'Office is in Porto. Badge pickup at the Lisbon front desk. Parking spot 14.',
      id: 'memory:memory:0:new',
      message: 'corrected memory',
      ok: true
    })
    const { onCorrected } = mount()
    const correct = screen.getByRole('button', { name: 'Correct selection' }) as HTMLButtonElement
    expect(correct.disabled).toBe(true)

    select(SECOND, SECOND + 'Porto'.length)
    fireEvent.click(correct)

    // A repeated phrase names every copy; the selected one is the one picked.
    expect(screen.getByText('This phrase appears 2 times. Choose the one to correct:')).toBeTruthy()
    const [first, second] = screen.getAllByRole('radio') as HTMLInputElement[]
    expect([first.checked, second.checked]).toEqual([false, true])

    fireEvent.change(screen.getByRole('textbox', { name: 'Corrected phrase' }), { target: { value: 'Lisbon' } })
    expect(screen.getByRole('group', { name: 'Preview' }).textContent).toContain(
      'Office is in Porto. Badge pickup at the Lisbon front desk. Parking spot 14.'
    )
    fireEvent.click(screen.getByRole('button', { name: 'Save correction' }))

    await waitFor(() =>
      expect(onCorrected).toHaveBeenCalledWith({
        content: expect.stringContaining('Lisbon front'),
        nodeId: 'memory:memory:0:new'
      })
    )
    expect(vi.mocked(correctLearningNode)).toHaveBeenCalledWith(
      'memory:memory:0:abc',
      { entry: NOTE, replacement: 'Lisbon', selected: 'Porto', start: SECOND },
      owner
    )
  })

  it('keeps the draft and says why when the memory changed underneath, and never sends to another backend', async () => {
    vi.mocked(correctLearningNode).mockRejectedValue(
      new Error(
        `Error invoking remote method 'hermes:api': Error: 409: {"detail":"This memory changed since you opened it."}`
      )
    )
    let current = true
    const { onCorrected, onOwnerMoved } = mount(() => current)

    select(0, 'Office'.length)
    fireEvent.click(screen.getByRole('button', { name: 'Correct selection' }))
    expect(screen.queryByRole('radio')).toBeNull()
    fireEvent.change(screen.getByRole('textbox', { name: 'Corrected phrase' }), { target: { value: 'HQ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save correction' }))

    expect((await screen.findByRole('alert')).textContent).toBe('Not saved: This memory changed since you opened it.')
    expect(onCorrected).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Save correction' })).toBeTruthy()

    current = false
    fireEvent.click(screen.getByRole('button', { name: 'Save correction' }))
    expect(onOwnerMoved).toHaveBeenCalled()
    expect(vi.mocked(correctLearningNode)).toHaveBeenCalledTimes(1)
  })
})
