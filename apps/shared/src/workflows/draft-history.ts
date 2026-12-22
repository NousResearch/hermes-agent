import { type RefObject, useCallback, useEffect, useReducer, useRef } from 'react'

import { isRedoShortcut, isUndoShortcut } from '../undo-shortcuts'

import type { Step, StepConfig, Workflow } from './model'

const HISTORY_LIMIT = 100
const TYPING_WINDOW_MS = 600
const TEXT_FIELDS = new Set(['title', 'source', 'prompt', 'schedule', 'route', 'message', 'path'])

type Entry = { draft: Workflow; reframe?: boolean }
export type EditOptions = { group?: string; reframe?: boolean }
type TypingBurst = { key: string; at: number }
export interface DraftHistory {
  draft: Workflow | null
  checkpoint: Workflow | null
  past: Entry[]
  future: Entry[]
  frameRevision: number
  sourceRevision: number
  typing?: TypingBurst
}

export type HistoryAction =
  | { type: 'open'; draft: Workflow | null }
  | { type: 'saved'; draft: Workflow }
  | { type: 'edit'; update: (draft: Workflow) => Workflow; options: EditOptions; at: number }
  | { type: 'undo' | 'redo' }

export const EMPTY_HISTORY: DraftHistory = {
  draft: null,
  checkpoint: null,
  past: [],
  future: [],
  frameRevision: 0,
  sourceRevision: 0
}

/** Coalesce only consecutive changes to one text field. Other settings are separate undo entries. */
export function stepEditOptions(step: Step, config: StepConfig): EditOptions {
  const before = step.config as Record<string, unknown>
  const after = config as Record<string, unknown>
  const changed = Object.keys({ ...before, ...after }).filter(key => before[key] !== after[key])
  return changed.length === 1 && TEXT_FIELDS.has(changed[0]) ? { group: `${step.id}:${changed[0]}` } : {}
}

/** Bank an immutable draft once per committed edit or burst of typing. */
function record(state: DraftHistory, action: Extract<HistoryAction, { type: 'edit' }>): DraftHistory {
  if (!state.draft) {
    return state
  }
  const draft = action.update(state.draft)
  if (draft === state.draft) {
    return state
  }

  const { group, reframe } = action.options
  const typing = group ? { key: group, at: action.at } : undefined
  const continuing = typing && typing.key === state.typing?.key && typing.at - state.typing.at < TYPING_WINDOW_MS
  const past = continuing ? state.past : [...state.past.slice(1 - HISTORY_LIMIT), { draft: state.draft, reframe }]
  return { ...state, draft, past, future: [], typing }
}

/** Identify restores that must refresh an embedded editor's own text buffer. */
function editorSourceChanged(previous: Workflow, restored: Workflow): boolean {
  const source = (step: Step) =>
    step.kind === 'script' ? step.config.source : step.kind === 'agent' ? step.config.prompt : undefined
  const texts = new Map(previous.scenario.steps.map(step => [step.id, source(step)]))
  return restored.scenario.steps.some(step => texts.get(step.id) !== source(step))
}

/** Move between drafts while keeping the saved checkpoint independent from history. */
function restore(state: DraftHistory, undo: boolean): DraftHistory {
  const from = undo ? state.past : state.future
  const next = from.at(-1)
  if (!state.draft || !next) {
    return state
  }
  const previous = { draft: state.draft, reframe: next.reframe }
  return {
    ...state,
    draft: next.draft,
    typing: undefined,
    past: undo ? from.slice(0, -1) : [...state.past, previous],
    future: undo ? [...state.future, previous] : from.slice(0, -1),
    frameRevision: state.frameRevision + Number(Boolean(next.reframe)),
    sourceRevision: state.sourceRevision + Number(editorSourceChanged(previous.draft, next.draft))
  }
}

/** Maintain one history per open workflow and track the exact version acknowledged by Save. */
export function reduceDraftHistory(state: DraftHistory, action: HistoryAction): DraftHistory {
  switch (action.type) {
    case 'open':
      return { ...EMPTY_HISTORY, draft: action.draft, checkpoint: action.draft }
    case 'saved':
      return state.draft?.id === action.draft.id ? { ...state, checkpoint: action.draft, typing: undefined } : state
    case 'edit':
      return record(state, action)
    case 'undo':
      return restore(state, true)
    case 'redo':
      return restore(state, false)
  }
}

export interface HistoryCommands {
  undo: () => void
  redo: () => void
  canUndo: boolean
  canRedo: boolean
}

/** Give the workflow history the shortcut when the canvas owns focus, with a fallback after a removed control. */
function useWorkflowUndoKeys(root: RefObject<HTMLElement | null>, commands: HistoryCommands) {
  const { undo, redo, canUndo, canRedo } = commands
  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || !(event.target instanceof Element)) {
        return
      }
      const scope = root.current
      const target = event.target
      if (!scope || (!scope.contains(target) && target !== document.body)) {
        return
      }
      // Inputs and contenteditable hosts, including CodeMirror, keep their own text history.
      if (target.closest('input, textarea, select, [role="textbox"], [contenteditable]:not([contenteditable=false])')) {
        return
      }
      const restoreDraft = canUndo && isUndoShortcut(event) ? undo : canRedo && isRedoShortcut(event) ? redo : null
      if (!restoreDraft) {
        return
      }
      event.preventDefault()
      restoreDraft()
    }
    window.addEventListener('keydown', keydown)
    return () => window.removeEventListener('keydown', keydown)
  }, [root, undo, redo, canUndo, canRedo])
}

/** Attach a draft timeline and its keyboard commands to one workflow editor. */
export function useDraftHistory(busy: boolean) {
  const [history, dispatch] = useReducer(reduceDraftHistory, EMPTY_HISTORY)
  const root = useRef<HTMLElement>(null)
  const undo = useCallback(() => dispatch({ type: 'undo' }), [])
  const redo = useCallback(() => dispatch({ type: 'redo' }), [])
  const commands = {
    undo,
    redo,
    canUndo: !busy && history.past.length > 0,
    canRedo: !busy && history.future.length > 0
  }
  useWorkflowUndoKeys(root, commands)

  return {
    history,
    root,
    commands,
    dirty: history.draft !== history.checkpoint,
    openDraft: (draft: Workflow | null) => dispatch({ type: 'open', draft }),
    markSaved: (draft: Workflow) => dispatch({ type: 'saved', draft }),
    edit: (update: (draft: Workflow) => Workflow, options: EditOptions = {}) =>
      dispatch({ type: 'edit', update, options, at: Date.now() })
  }
}
