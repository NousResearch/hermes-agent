// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

let content: unknown[] = []

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'm1', status: { type: 'complete' }, content } })
}))

const { ALL_PARTS, FoldedMessageMark, TurnWorkFoldContext } = await import('./turn-work-fold')

function folded(parts: unknown[]) {
  content = parts

  return render(
    <TurnWorkFoldContext value={{ cutoffs: { m1: ALL_PARTS }, folded: true, lateAfter: {}, summaryOwned: new Set() }}>
      <FoldedMessageMark />
    </TurnWorkFoldContext>
  ).container.querySelector('[data-slot="aui_work-folded-message"]')
}

const saved = JSON.stringify({ success: true, name: 'Call the bank', undo: { job_id: '0a1b2c3d4e5f' } })

afterEach(cleanup)

describe("a bubble the turn's 'Worked for' line folds away", () => {
  it('stays when it saved a job without a card, so its Undo is in sight', () => {
    expect(folded([{ type: 'tool-call', toolName: 'cronjob_manage', args: {}, result: saved }])).toBeNull()
  })

  it('still folds when its cron call saved nothing to undo', () => {
    const listed = JSON.stringify({ success: true, jobs: [] })
    expect(folded([{ type: 'tool-call', toolName: 'cronjob_manage', args: {}, result: listed }])).not.toBeNull()
  })
})
