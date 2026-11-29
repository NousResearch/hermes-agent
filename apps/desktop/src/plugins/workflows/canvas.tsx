import { type DragEvent, type PointerEvent, useId, useRef, useState } from 'react'

import { draggedStep, STEP_DRAG_TYPE, type AddableStep } from './canvas-dock'
import { edgeKey, KIND_LABEL, ports, type Edge, type Position, position, type Run,
  type Step, stepOutcome, stepTitle, type Workflow } from './model'

interface CanvasProps {
  scenario: Workflow['scenario']
  selection: string
  run?: Run
  choose: (id: string) => void
  move: (id: string, to: Position) => void
  add: (kind: AddableStep, to: Position) => void
  connect: (edge: Edge) => void
}

type Outlet = Pick<Edge, 'source' | 'sourceHandle'>
type NodeLayout = { at: Position; height: number; outlets: string[] }
const WIDTH = 154
const MIN_HEIGHT = 62

/** Convert coordinates on the screen into coordinates on the scrolling graph. */
function graphPoint(element: HTMLElement, clientX: number, clientY: number): Position {
  const bounds = element.getBoundingClientRect()
  return { x: Math.max(0, Math.min(9800, clientX - bounds.left)),
    y: Math.max(0, Math.min(9800, clientY - bounds.top)) }
}

/** Derive the stable locations for wires and the controls that anchor them. */
function layout(step: Step, at: Position): NodeLayout {
  const outlets = ports(step)
  return { at, height: Math.max(MIN_HEIGHT, outlets.length * 21 + 18), outlets }
}

/** Anchor an outgoing wire at the center of its named port. */
function outlet(layout: NodeLayout, handle: string): Position {
  const index = Math.max(0, layout.outlets.indexOf(handle))
  return { x: layout.at.x + WIDTH, y: layout.at.y + layout.height * (index + 1) / (layout.outlets.length + 1) }
}

/** Bend wires outward from the ports, including when a target lies to the left. */
function wire(from: Position, to: Position): string {
  const bend = Math.max(38, Math.abs(to.x - from.x) * .48)
  return `M ${from.x} ${from.y} C ${from.x + bend} ${from.y}, ${to.x - bend} ${to.y}, ${to.x} ${to.y}`
}

/** Render the live graph and handle canvas drops plus pointer and keyboard connections. */
export function Canvas({ scenario, selection, run, choose, move, add, connect }: CanvasProps) {
  const graph = useRef<HTMLDivElement>(null)
  const arrow = useId()
  const [preview, setPreview] = useState<{ id: string; at: Position }>()
  const [armed, setArmed] = useState<Outlet>()
  const [pointer, setPointer] = useState<Position>()
  const portStart = useRef<Position | null>(null)
  const locations = new Map(scenario.steps.map((step, index) =>
    [step.id, layout(step, preview?.id === step.id ? preview.at : step.position ?? position(index))]))
  const width = Math.max(640, ...Array.from(locations.values(), item => item.at.x + WIDTH + 100))
  const height = Math.max(410, ...Array.from(locations.values(), item => item.at.y + item.height + 120))

  /** Resolve a click or keyboard activation at the target end of an armed edge. */
  function select(step: Step) {
    if (armed && step.kind !== 'trigger' && step.id !== armed.source) {
      connect({ ...armed, target: step.id })
      setArmed(undefined)
    } else {
      choose(step.id)
    }
  }

  /** Capture the pointer so a connection can continue beyond the source port. */
  function beginPort(event: PointerEvent<HTMLButtonElement>, source: Outlet) {
    if (event.button !== 0) return
    event.preventDefault()
    portStart.current = { x: event.clientX, y: event.clientY }
    setArmed(source)
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  /** Preview a wire only after the gesture has left the source port. */
  function movePort(event: PointerEvent<HTMLButtonElement>) {
    const start = portStart.current
    if (graph.current && start && Math.hypot(event.clientX - start.x, event.clientY - start.y) > 4) {
      setPointer(graphPoint(graph.current, event.clientX, event.clientY))
    }
  }

  /** Resolve the destination underneath the captured pointer and settle the gesture. */
  function finishPort(event: PointerEvent<HTMLButtonElement>, source: Outlet) {
    const start = portStart.current
    if (!start) return
    portStart.current = null
    setPointer(undefined)
    if (Math.hypot(event.clientX - start.x, event.clientY - start.y) <= 4) return
    const id = document.elementFromPoint(event.clientX, event.clientY)
      ?.closest<HTMLElement>('[data-workflow-target]')?.dataset.workflowTarget
    if (id && id !== source.source) connect({ ...source, target: id })
    setArmed(undefined)
  }

  /** Drop a dock item at the pointer after accounting for canvas scrolling. */
  function drop(event: DragEvent) {
    const kind = draggedStep(event.dataTransfer)
    if (!kind || !graph.current) return
    event.preventDefault()
    add(kind, graphPoint(graph.current, event.clientX - WIDTH / 2, event.clientY - MIN_HEIGHT / 2))
  }

  return <div className="workflows-viewport" aria-label="Workflow canvas" onDrop={drop}
    onDragOver={event => {
      if (!event.dataTransfer.types.includes(STEP_DRAG_TYPE)) return
      event.preventDefault()
      event.dataTransfer.dropEffect = 'copy'
    }} onKeyDown={event => {
      if (event.key === 'Escape') { setArmed(undefined); setPointer(undefined) }
    }}>
    <div className="workflows-canvas" style={{ width, height }} ref={graph}
      onClick={event => { if (event.target === event.currentTarget) setArmed(undefined) }}>
      <svg aria-hidden="true" className="workflows-wires" width="100%" height="100%">
        <defs>
          <marker id={arrow} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 1 1 L 9 5 L 1 9" fill="none" stroke="currentColor" strokeWidth="1.6" />
          </marker>
        </defs>
        {scenario.edges.map(edge => {
          const start = locations.get(edge.source)
          const end = locations.get(edge.target)
          return start && end && <path key={edgeKey(edge)} markerEnd={`url(#${arrow})`}
            d={wire(outlet(start, edge.sourceHandle), { x: end.at.x, y: end.at.y + end.height / 2 })} />
        })}
        {armed && <DraftWire layout={locations.get(armed.source)} handle={armed.sourceHandle} pointer={pointer} />}
      </svg>
      {scenario.steps.map(step => <CanvasNode key={step.id} step={step} layout={locations.get(step.id)!}
        selected={selection === step.id} status={run?.nodes[step.id]} armed={armed}
        select={() => select(step)} move={to => move(step.id, to)}
        preview={to => setPreview(to ? { id: step.id, at: to } : undefined)}
        begin={(event, source) => beginPort(event, source)} track={movePort} finish={finishPort}
        cancel={() => { portStart.current = null; setPointer(undefined); setArmed(undefined) }} arm={setArmed} />)}
    </div>
  </div>
}

/** Draw the pending wire above existing connections until the pointer reaches a destination. */
function DraftWire({ layout, handle, pointer }: { layout?: NodeLayout; handle: string; pointer?: Position }) {
  return layout && pointer ? <path className="workflows-wire-preview" d={wire(outlet(layout, handle), pointer)} /> : null
}

interface CanvasNodeProps {
  step: Step
  layout: NodeLayout
  status?: Run['nodes'][string]
  selected: boolean
  armed?: Outlet
  select: () => void
  move: (to: Position) => void
  preview: (to?: Position) => void
  begin: (event: PointerEvent<HTMLButtonElement>, source: Outlet) => void
  track: (event: PointerEvent<HTMLButtonElement>) => void
  finish: (event: PointerEvent<HTMLButtonElement>, source: Outlet) => void
  cancel: () => void
  arm: (outlet: Outlet) => void
}

/** Keep node movement independent of port gestures and open settings only on activation. */
function CanvasNode({ step, layout, status, selected, armed, select, move, preview,
  begin, track, finish, cancel, arm }: CanvasNodeProps) {
  const drag = useRef<{ start: Position; at: Position; next?: Position } | undefined>(undefined)
  const suppressClick = useRef(false)
  const { at, outlets, height } = layout
  return <div className="workflows-node" data-workflow-target={step.kind !== 'trigger' ? step.id : undefined}
    data-outcome={status?.status} data-connecting={Boolean(armed && armed.source !== step.id && step.kind !== 'trigger')}
    style={{ left: at.x, top: at.y, width: WIDTH, height }}>
    <button type="button" className="workflows-node-card" aria-pressed={selected} title={status ? stepOutcome(status) : undefined}
      onPointerDown={event => {
        if (event.button !== 0) return
        suppressClick.current = false
        drag.current = { start: { x: event.clientX, y: event.clientY }, at }
        event.currentTarget.setPointerCapture(event.pointerId)
      }}
      onPointerMove={event => {
        const active = drag.current
        if (!active) return
        const dx = event.clientX - active.start.x
        const dy = event.clientY - active.start.y
        if (Math.hypot(dx, dy) <= 4 && !active.next) return
        active.next = { x: Math.max(0, Math.min(9800, active.at.x + dx)), y: Math.max(0, Math.min(9800, active.at.y + dy)) }
        preview(active.next)
      }}
      onPointerUp={() => {
        if (drag.current?.next) {
          move(drag.current.next)
          suppressClick.current = true
        }
        drag.current = undefined
        preview()
      }}
      onPointerCancel={() => { drag.current = undefined; preview() }}
      onClick={() => { if (!suppressClick.current) select(); suppressClick.current = false }}>
      <span>{stepTitle(step)}</span><small>{status ? stepOutcome(status) : `${KIND_LABEL[step.kind]} · ${step.id}`}</small>
    </button>
    {step.kind !== 'trigger' && <button className="workflows-port workflows-inlet" type="button"
      aria-label={`Input of ${stepTitle(step)}`} title="Input" onClick={select} />}
    {outlets.map((handle, index) => {
      const source = { source: step.id, sourceHandle: handle }
      return <button key={handle} className="workflows-port workflows-outlet" type="button"
        style={{ top: height * (index + 1) / (outlets.length + 1) }}
        aria-label={`Output ${handle} of ${stepTitle(step)}`} title={`Output: ${handle}`}
        aria-pressed={armed?.source === step.id && armed.sourceHandle === handle} onPointerDown={event => begin(event, source)}
        onPointerMove={track} onPointerUp={event => finish(event, source)} onPointerCancel={cancel}
        onClick={event => { if (event.detail === 0) arm(source) }}>
        {outlets.length > 1 && <span>{handle}</span>}
      </button>
    })}
  </div>
}
