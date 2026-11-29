import { KIND_LABEL, type StepKind } from './model'

export const STEP_DRAG_TYPE = 'application/x-hermes-workflow-step'
const STEP_TYPES = ['script', 'if', 'switch', 'agent', 'approval', 'wait'] as const satisfies readonly StepKind[]
export type AddableStep = typeof STEP_TYPES[number]

/** Decode a step from a drag that began in the workflow dock. */
export function draggedStep(data: DataTransfer): AddableStep | undefined {
  return STEP_TYPES.find(kind => kind === data.getData(STEP_DRAG_TYPE))
}

/** Offer the same node creation by click, keyboard, or drag from the canvas dock. */
export function CanvasDock({ add, format, full }: { add: (kind: AddableStep) => void; format: () => void; full: boolean }) {
  return <div className="workflows-dock" role="toolbar" aria-label="Canvas tools">
    {STEP_TYPES.map(kind => <button key={kind} type="button" disabled={full} draggable={!full}
      aria-label={`Add ${KIND_LABEL[kind]} step`} onClick={() => add(kind)}
      onDragStart={event => {
        event.dataTransfer.setData(STEP_DRAG_TYPE, kind)
        event.dataTransfer.effectAllowed = 'copy'
      }}>{KIND_LABEL[kind]}</button>)}
    <button className="workflows-format" type="button" onClick={format} title="Format the graph left to right">Format</button>
  </div>
}

interface CanvasNavigationProps {
  zoom: number
  min: number
  max: number
  magnify: (direction: 1 | -1) => void
  fit: () => void
}

/** Keep the current zoom and framing commands visible without obstructing the editor. */
export function CanvasNavigation({ zoom, min, max, magnify, fit }: CanvasNavigationProps) {
  return <div className="workflows-navigation" role="toolbar" aria-label="Canvas navigation">
    <button type="button" aria-label="Zoom out" title="Zoom out (−)" disabled={zoom <= min}
      onClick={() => magnify(-1)}>−</button>
    <output aria-label="Canvas zoom">{Math.round(zoom * 100)}%</output>
    <button type="button" aria-label="Zoom in" title="Zoom in (+)" disabled={zoom >= max}
      onClick={() => magnify(1)}>+</button>
    <button type="button" aria-label="Fit to view" title="Fit to view (0)" onClick={fit}>Fit</button>
  </div>
}
