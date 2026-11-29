import { type PointerEvent, useRef, useState } from 'react'

import { edgeKey, KIND_LABEL, type Position, position, type Run, stepOutcome, stepTitle, type Workflow } from './model'

interface CanvasProps {
  scenario: Workflow['scenario']
  selection: string
  run?: Run
  choose: (id: string) => void
  move: (id: string, to: Position) => void
}
const WIDTH = 154
const HEIGHT = 54

/** Render the draft graph and preview pointer movement before updating its stored layout. */
export function Canvas({ scenario, selection, run, choose, move }: CanvasProps) {
  const dragging = useRef<{ id: string; start: Position; origin: Position } | null>(null)
  const [preview, setPreview] = useState<{ id: string; at: Position } | null>(null)
  const locations = new Map(scenario.steps.map((step, index) =>
    [step.id, preview?.id === step.id ? preview.at : step.position ?? position(index)]))
  const width = Math.max(620, ...Array.from(locations.values(), at => at.x + WIDTH + 40))
  const height = Math.max(350, ...Array.from(locations.values(), at => at.y + HEIGHT + 54))

  /** Capture the initial position and pointer so dragging continues outside the node. */
  function down(event: PointerEvent<HTMLButtonElement>, id: string) {
    if (event.button !== 0) return
    choose(id)
    dragging.current = { id, start: { x: event.clientX, y: event.clientY }, origin: locations.get(id)! }
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  /** Move the preview within the scrollable canvas without changing the draft. */
  function drag(event: PointerEvent<HTMLButtonElement>) {
    const active = dragging.current
    if (!active) return
    const x = Math.max(0, Math.min(3000, active.origin.x + event.clientX - active.start.x))
    const y = Math.max(0, Math.min(3000, active.origin.y + event.clientY - active.start.y))
    setPreview({ id: active.id, at: { x, y } })
  }

  /** Commit a completed drag and discard previews from cancelled gestures. */
  function finish(commit: boolean) {
    if (commit && preview) move(preview.id, preview.at)
    dragging.current = null
    setPreview(null)
  }

  return <div className="workflows-viewport" aria-label="Workflow canvas">
    <div className="workflows-canvas" style={{ width, height }}>
      {scenario.edges.map(edge => {
        const start = locations.get(edge.source)
        const end = locations.get(edge.target)
        if (!start || !end) return null
        const dx = end.x - start.x - WIDTH
        const dy = end.y - start.y
        const angle = Math.atan2(dy, dx)
        const label = edge.sourceHandle === 'out' ? '' : edge.sourceHandle
        return <div key={edgeKey(edge)} className="workflows-wire" aria-hidden="true"
          style={{ left: start.x + WIDTH, top: start.y + HEIGHT / 2, width: Math.hypot(dx, dy),
            transform: `rotate(${angle}rad)` }}>
          {label && <span style={{ transform: `translateX(-50%) rotate(${-angle}rad)` }}>{label}</span>}
        </div>
      })}
      {scenario.steps.map(step => {
        const at = locations.get(step.id)!
        const node = run && Object.hasOwn(run.nodes, step.id) ? run.nodes[step.id] : undefined
        return <button key={step.id} type="button" className="workflows-node" aria-pressed={selection === step.id}
          data-outcome={node?.status} title={node ? stepOutcome(node) : undefined}
          style={{ left: at.x, top: at.y, width: WIDTH, height: HEIGHT }}
          onPointerDown={event => down(event, step.id)} onPointerMove={drag}
          onPointerUp={() => finish(true)} onPointerCancel={() => finish(false)}
          onClick={() => choose(step.id)}>
          <span>{stepTitle(step)}</span><small>{node ? stepOutcome(node) : `${KIND_LABEL[step.kind]} · ${step.id}`}</small>
        </button>
      })}
    </div>
  </div>
}
