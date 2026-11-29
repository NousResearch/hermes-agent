import { KIND_LABEL, type StepKind } from './model'

export const STEP_DRAG_TYPE = 'application/x-hermes-workflow-step'
const STEP_TYPES = ['script', 'if', 'switch', 'agent', 'approval', 'wait'] as const satisfies readonly StepKind[]
export type AddableStep = typeof STEP_TYPES[number]

/** Decode a step from a drag that began in the workflow dock. */
export function draggedStep(data: DataTransfer): AddableStep | undefined {
  return STEP_TYPES.find(kind => kind === data.getData(STEP_DRAG_TYPE))
}

/** Offer the same node creation by click, keyboard, or drag from the canvas dock. */
export function CanvasDock({ add, arrange, full }: { add: (kind: AddableStep) => void; arrange: () => void; full: boolean }) {
  return <div className="workflows-dock" role="toolbar" aria-label="Canvas tools">
    {STEP_TYPES.map(kind => <button key={kind} type="button" disabled={full} draggable={!full}
      aria-label={`Add ${KIND_LABEL[kind]} step`} onClick={() => add(kind)}
      onDragStart={event => {
        event.dataTransfer.setData(STEP_DRAG_TYPE, kind)
        event.dataTransfer.effectAllowed = 'copy'
      }}>{KIND_LABEL[kind]}</button>)}
    <button type="button" onClick={arrange}>Arrange steps</button>
  </div>
}
