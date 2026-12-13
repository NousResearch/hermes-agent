import { type DragEvent, type PointerEvent, useContext, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { MAX_ZOOM, MIN_ZOOM, useCanvasCamera } from './canvas-camera'
import { type AddableStep, CanvasDock, CanvasNavigation, draggedStep, STEP_DRAG_TYPE } from './canvas-dock'
import {
  formatScenario,
  graphBounds,
  MAX_NODE_WIDTH,
  MIN_NODE_HEIGHT,
  MIN_NODE_WIDTH,
  nodeHeight
} from './canvas-layout'
import type { HistoryCommands } from './draft-history'
import {
  type Edge,
  edgeKey,
  isTrigger,
  ports,
  type Position,
  position,
  type Run,
  type Step,
  stepKindLabel,
  stepOutcome,
  stepTitle,
  type Workflow
} from './model'
import { type PluginBlock, PluginBlocks } from './plugin-blocks'

interface CanvasProps {
  scenario: Workflow['scenario']
  selection: string
  run?: Run
  choose: (id: string) => void
  move: (id: string, to: Position) => void
  add: (kind: AddableStep | PluginBlock, to?: Position) => void
  connect: (edge: Edge) => void
  format: (scenario: Workflow['scenario']) => void
  history: HistoryCommands
  frameRevision: number
}

type Outlet = Pick<Edge, 'source' | 'sourceHandle'>
type NodeLayout = { at: Position; width: number; height: number; outlets: string[] }
/** Invert the current canvas transform to place a point in graph coordinates. */
function graphPoint(element: HTMLElement, zoom: number, clientX: number, clientY: number): Position {
  const bounds = element.getBoundingClientRect()
  return { x: (clientX - bounds.left) / zoom, y: (clientY - bounds.top) / zoom }
}

/** Keep a changed node inside the coordinates accepted by saved workflows. */
function nodePoint({ x, y }: Position): Position {
  return { x: Math.max(-9800, Math.min(9800, x)), y: Math.max(-9800, Math.min(9800, y)) }
}

/** Derive the stable locations for wires and the controls that anchor them. */
function layout(step: Step, at: Position, width = MIN_NODE_WIDTH): NodeLayout {
  const outlets = ports(step)
  return { at, width, height: nodeHeight(step), outlets }
}

/** Anchor an outgoing wire at the center of its named port. */
function outlet(layout: NodeLayout, handle: string): Position {
  const index = Math.max(0, layout.outlets.indexOf(handle))
  return { x: layout.at.x + layout.width, y: layout.at.y + (layout.height * (index + 1)) / (layout.outlets.length + 1) }
}

/** Bend wires outward from the ports, including when a target lies to the left. */
function wire(from: Position, to: Position): string {
  const bend = Math.max(38, Math.abs(to.x - from.x) * 0.48)
  return `M ${from.x} ${from.y} C ${from.x + bend} ${from.y}, ${to.x - bend} ${to.y}, ${to.x} ${to.y}`
}

/** Render the live graph and handle canvas drops plus pointer and keyboard connections. */
export function Canvas({
  scenario,
  selection,
  run,
  choose,
  move,
  add,
  connect,
  format,
  history,
  frameRevision
}: CanvasProps) {
  const graph = useRef<HTMLDivElement>(null)
  const arrow = useId()
  const blocks = useContext(PluginBlocks)
  const [widths, setWidths] = useState<ReadonlyMap<string, number>>(() => new Map())
  useLayoutEffect(() => {
    const nodes = graph.current?.querySelectorAll<HTMLElement>('[data-workflow-node]')
    if (!nodes) {
      return
    }
    // Layout widths exclude the canvas transform, so zooming never changes graph coordinates.
    const measure = () => {
      const next = new Map(Array.from(nodes, node => [node.dataset.workflowNode!, node.offsetWidth || MIN_NODE_WIDTH]))
      setWidths(current =>
        next.size === current.size && [...next].every(([id, width]) => current.get(id) === width) ? current : next
      )
    }
    measure()
    if (typeof ResizeObserver === 'undefined') {
      return
    }
    const observer = new ResizeObserver(measure)
    nodes.forEach(node => observer.observe(node))
    return () => observer.disconnect()
  }, [scenario.steps, run])
  const bounds = useMemo(() => graphBounds(scenario.steps, widths), [scenario.steps, widths])
  const navigation = useCanvasCamera(bounds, frameRevision, widths.size === scenario.steps.length)
  const { x, y, zoom } = navigation.camera
  const [preview, setPreview] = useState<{ id: string; at: Position }>()
  const [armed, setArmed] = useState<Outlet>()
  const [pointer, setPointer] = useState<Position>()
  const portStart = useRef<Position | null>(null)
  const locations = useMemo(
    () =>
      new Map(
        scenario.steps.map((step, index) => [
          step.id,
          layout(step, preview?.id === step.id ? preview.at : (step.position ?? position(index)), widths.get(step.id))
        ])
      ),
    [scenario.steps, preview, widths]
  )
  const grid = Math.max(8, 18 * zoom)

  /** Resolve a click or keyboard activation at the target end of an armed edge. */
  function select(step: Step) {
    if (armed && !isTrigger(step.kind) && step.id !== armed.source) {
      connect({ ...armed, target: step.id })
      setArmed(undefined)
    } else {
      choose(step.id)
    }
  }

  /** Capture the pointer so a connection can continue beyond the source port. */
  function beginPort(event: PointerEvent<HTMLButtonElement>, source: Outlet) {
    if (event.button !== 0) {
      return
    }
    event.preventDefault()
    portStart.current = { x: event.clientX, y: event.clientY }
    setArmed(source)
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  /** Preview a wire only after the gesture has left the source port. */
  function movePort(event: PointerEvent<HTMLButtonElement>) {
    const start = portStart.current
    if (graph.current && start && Math.hypot(event.clientX - start.x, event.clientY - start.y) > 4) {
      setPointer(graphPoint(graph.current, zoom, event.clientX, event.clientY))
    }
  }

  /** Resolve the destination underneath the captured pointer and settle the gesture. */
  function finishPort(event: PointerEvent<HTMLButtonElement>, source: Outlet) {
    const start = portStart.current
    if (!start) {
      return
    }
    portStart.current = null
    setPointer(undefined)
    if (Math.hypot(event.clientX - start.x, event.clientY - start.y) <= 4) {
      return
    }
    const id = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>('[data-workflow-target]')
      ?.dataset.workflowTarget
    if (id && id !== source.source) {
      connect({ ...source, target: id })
    }
    setArmed(undefined)
  }

  /** Drop a dock item at the pointer in the transformed canvas. */
  function drop(event: DragEvent) {
    const kind = draggedStep(event.dataTransfer, blocks)
    if (!kind || !graph.current) {
      return
    }
    event.preventDefault()
    const point = graphPoint(graph.current, zoom, event.clientX, event.clientY)
    add(kind, nodePoint({ x: point.x - MIN_NODE_WIDTH / 2, y: point.y - MIN_NODE_HEIGHT / 2 }))
  }

  /** Apply the new graph coordinates and immediately frame the result. */
  function formatAndFit() {
    const next = formatScenario(scenario, widths)
    format(next)
    navigation.fit(graphBounds(next.steps, widths))
  }

  return (
    <>
      <div
        aria-label="Workflow canvas"
        className="workflows-viewport"
        data-panning={navigation.panning}
        onAuxClick={event => {
          if (event.button === 1) {
            event.preventDefault()
          }
        }}
        onClick={event => {
          if (!(event.target as Element).closest('.workflows-node')) {
            setArmed(undefined)
          }
        }}
        onDragOver={event => {
          if (!event.dataTransfer.types.includes(STEP_DRAG_TYPE)) {
            return
          }
          event.preventDefault()
          event.dataTransfer.dropEffect = 'copy'
        }}
        onDrop={drop}
        onKeyDown={event => {
          if (event.key === 'Escape') {
            setArmed(undefined)
            setPointer(undefined)
          }
          navigation.key(event, bounds)
        }}
        onLostPointerCapture={navigation.stop}
        onPointerCancel={navigation.stop}
        onPointerDown={navigation.start}
        onPointerMove={navigation.move}
        onPointerUp={navigation.stop}
        ref={navigation.viewport}
        style={{ backgroundPosition: `${x % grid}px ${y % grid}px`, backgroundSize: `${grid}px ${grid}px` }}
        tabIndex={0}
      >
        <div className="workflows-canvas" ref={graph} style={{ transform: `translate(${x}px, ${y}px) scale(${zoom})` }}>
          <svg aria-hidden="true" className="workflows-wires" height="1" width="1">
            <defs>
              <marker id={arrow} markerHeight="6" markerWidth="6" orient="auto" refX="9" refY="5" viewBox="0 0 10 10">
                <path d="M 1 1 L 9 5 L 1 9" fill="none" stroke="currentColor" strokeWidth="1.6" />
              </marker>
            </defs>
            {scenario.edges.map(edge => {
              const start = locations.get(edge.source)
              const end = locations.get(edge.target)
              return (
                start &&
                end && (
                  <path
                    d={wire(outlet(start, edge.sourceHandle), { x: end.at.x, y: end.at.y + end.height / 2 })}
                    key={edgeKey(edge)}
                    markerEnd={`url(#${arrow})`}
                  />
                )
              )
            })}
            {armed && <DraftWire handle={armed.sourceHandle} layout={locations.get(armed.source)} pointer={pointer} />}
          </svg>
          {scenario.steps.map(step => (
            <CanvasNode
              arm={setArmed}
              armed={armed}
              begin={(event, source) => beginPort(event, source)}
              cancel={() => {
                portStart.current = null
                setPointer(undefined)
                setArmed(undefined)
              }}
              finish={finishPort}
              key={step.id}
              layout={locations.get(step.id)!}
              move={to => move(step.id, to)}
              preview={to => setPreview(to ? { id: step.id, at: to } : undefined)}
              select={() => select(step)}
              selected={selection === step.id}
              status={run?.nodes[step.id]}
              step={step}
              track={movePort}
              zoom={zoom}
            />
          ))}
        </div>
      </div>
      <CanvasDock add={add} format={formatAndFit} full={scenario.steps.length >= 80} history={history} />
      <CanvasNavigation
        fit={() => navigation.fit(bounds)}
        magnify={navigation.magnify}
        max={MAX_ZOOM}
        min={MIN_ZOOM}
        zoom={zoom}
      />
    </>
  )
}

/** Draw the pending wire above existing connections until the pointer reaches a destination. */
function DraftWire({ layout, handle, pointer }: { layout?: NodeLayout; handle: string; pointer?: Position }) {
  return layout && pointer ? (
    <path className="workflows-wire-preview" d={wire(outlet(layout, handle), pointer)} />
  ) : null
}

interface CanvasNodeProps {
  step: Step
  layout: NodeLayout
  status?: Run['nodes'][string]
  selected: boolean
  zoom: number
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
function CanvasNode({
  step,
  layout,
  status,
  selected,
  armed,
  zoom,
  select,
  move,
  preview,
  begin,
  track,
  finish,
  cancel,
  arm
}: CanvasNodeProps) {
  const drag = useRef<{ start: Position; at: Position; next?: Position } | undefined>(undefined)
  const suppressClick = useRef(false)
  const { at, outlets, height } = layout
  const title = stepTitle(step)
  const detail = status ? stepOutcome(status) : `${stepKindLabel(step)} · ${step.id}`
  return (
    <div
      className="workflows-node"
      data-connecting={Boolean(armed && armed.source !== step.id && !isTrigger(step.kind))}
      data-outcome={status?.status}
      data-workflow-node={step.id}
      data-workflow-target={!isTrigger(step.kind) ? step.id : undefined}
      style={{ left: at.x, top: at.y, height }}
    >
      <button
        aria-pressed={selected}
        className="workflows-node-card"
        onClick={() => {
          if (!suppressClick.current) {
            select()
          }
          suppressClick.current = false
        }}
        onPointerCancel={() => {
          drag.current = undefined
          preview()
        }}
        onPointerDown={event => {
          if (event.button !== 0) {
            return
          }
          suppressClick.current = false
          drag.current = { start: { x: event.clientX, y: event.clientY }, at }
          event.currentTarget.setPointerCapture(event.pointerId)
        }}
        onPointerMove={event => {
          const active = drag.current
          if (!active) {
            return
          }
          const dx = event.clientX - active.start.x
          const dy = event.clientY - active.start.y
          if (Math.hypot(dx, dy) <= 4 && !active.next) {
            return
          }
          active.next = nodePoint({ x: active.at.x + dx / zoom, y: active.at.y + dy / zoom })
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
        style={{ minInlineSize: MIN_NODE_WIDTH, maxInlineSize: MAX_NODE_WIDTH }}
        title={`${title}\n${detail}`}
        type="button"
      >
        <span>{title}</span>
        <small>{detail}</small>
      </button>
      {!isTrigger(step.kind) && (
        <button
          aria-label={`Input of ${title}`}
          className="workflows-port workflows-inlet"
          onClick={select}
          title="Input"
          type="button"
        />
      )}
      {outlets.map((handle, index) => {
        const source = { source: step.id, sourceHandle: handle }
        return (
          <button
            aria-label={`Output ${handle} of ${title}`}
            aria-pressed={armed?.source === step.id && armed.sourceHandle === handle}
            className="workflows-port workflows-outlet"
            key={handle}
            onClick={event => {
              if (event.detail === 0) {
                arm(source)
              }
            }}
            onPointerCancel={cancel}
            onPointerDown={event => begin(event, source)}
            onPointerMove={track}
            onPointerUp={event => finish(event, source)}
            style={{ top: (height * (index + 1)) / (outlets.length + 1) }}
            title={`Output: ${handle}`}
            type="button"
          >
            {outlets.length > 1 && <span>{handle}</span>}
          </button>
        )
      })}
    </div>
  )
}
