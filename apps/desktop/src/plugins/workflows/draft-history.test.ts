import { expect, it } from 'vitest'

import {
  EMPTY_HISTORY,
  type DraftHistory,
  type EditOptions,
  reduceDraftHistory
} from '@hermes/shared/workflows/draft-history'
import type { Workflow } from '@hermes/shared/workflows/model'

const original: Workflow = {
  id: 'graph',
  name: 'Graph',
  scenario: {
    version: 1,
    edges: [],
    steps: [{ id: 'trigger', kind: 'trigger', config: {}, position: { x: 21, y: 27 } }]
  }
}

/** Open a fresh editor with a saved checkpoint. */
function open(draft = original) {
  return reduceDraftHistory(EMPTY_HISTORY, { type: 'open', draft })
}

/** Supply action time explicitly so tests do not depend on timers. */
function edit(state: DraftHistory, update: (draft: Workflow) => Workflow, options: EditOptions = {}, at = 0) {
  return reduceDraftHistory(state, { type: 'edit', update, options, at })
}

it('restores Format as a single transaction and requests framing in both directions', () => {
  const formatted = edit(
    open(),
    draft => ({
      ...draft,
      scenario: { ...draft.scenario, steps: [{ ...draft.scenario.steps[0], position: { x: 200, y: 200 } }] }
    }),
    { reframe: true }
  )
  const moved = edit(formatted, draft => ({
    ...draft,
    scenario: { ...draft.scenario, steps: [{ ...draft.scenario.steps[0], position: { x: 321, y: 401 } }] }
  }))
  const undoneMove = reduceDraftHistory(moved, { type: 'undo' })
  expect(undoneMove.draft).toBe(formatted.draft)
  expect(undoneMove.frameRevision).toBe(0)
  const undoneFormat = reduceDraftHistory(undoneMove, { type: 'undo' })
  expect(undoneFormat.draft).toBe(original)
  expect(undoneFormat.frameRevision).toBe(1)
  const redo = reduceDraftHistory(undoneFormat, { type: 'redo' })
  expect(redo.draft).toBe(formatted.draft)
  expect(redo.frameRevision).toBe(2)
})

it('tracks the acknowledged save and drops redo only when a real edit replaces it', () => {
  const first = edit(open(), draft => ({ ...draft, name: 'First' }))
  const next = edit(first, draft => ({ ...draft, name: 'Next' }))
  const saving = reduceDraftHistory(next, { type: 'saved', draft: first.draft! })
  expect(saving.checkpoint).toBe(first.draft)
  expect(saving.draft).toBe(next.draft)
  const undo = reduceDraftHistory(saving, { type: 'undo' })
  expect(undo.draft).toBe(undo.checkpoint)
  expect(edit(undo, draft => draft)).toBe(undo)
  expect(undo.future).toHaveLength(1)
  const replaced = edit(undo, draft => ({ ...draft, name: 'Different' }))
  expect(replaced.future).toHaveLength(0)
  const reopened = reduceDraftHistory(replaced, { type: 'open', draft: original })
  expect(reopened.past).toHaveLength(0)
})

it('groups bursts of typing and requests a new code buffer only when restoring different source', () => {
  const withScript: Workflow = {
    ...original,
    scenario: {
      ...original.scenario,
      steps: [{ id: 'script', kind: 'script', config: { language: 'python', source: 'print(1)' } }]
    }
  }
  const code =
    (source: string) =>
    (draft: Workflow): Workflow => ({
      ...draft,
      scenario: { ...draft.scenario, steps: [{ ...draft.scenario.steps[0], config: { language: 'python', source } }] }
    })
  const first = edit(open(withScript), code('print(12)'), { group: 'script:source' }, 1000)
  const second = edit(first, code('print(123)'), { group: 'script:source' }, 1100)
  expect(second.past).toHaveLength(1)
  const undo = reduceDraftHistory(second, { type: 'undo' })
  expect(undo.draft).toBe(withScript)
  expect(undo.sourceRevision).toBe(1)
  const redo = reduceDraftHistory(undo, { type: 'redo' })
  expect(redo.draft).toBe(second.draft)
  expect(redo.sourceRevision).toBe(2)
})
