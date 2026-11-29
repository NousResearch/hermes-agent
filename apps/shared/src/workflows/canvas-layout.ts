import { isTrigger, ports, position, type Step, type Workflow } from './model'

export const MIN_NODE_WIDTH = 154
export const MAX_NODE_WIDTH = 320
export const MIN_NODE_HEIGHT = 62
const COLUMN_GAP = 96
const LANE_GAP = 52
const ORIGIN = 36
const POSITION_LIMIT = 9800

type Scenario = Workflow['scenario']
type NodeWidths = ReadonlyMap<string, number>
export type GraphBounds = { left: number; top: number; right: number; bottom: number }

/** Measure a node using the same outlet spacing as the canvas renderer. */
export function nodeHeight(step: Step): number {
  return Math.max(MIN_NODE_HEIGHT, ports(step).length * 21 + 18)
}

/** Bound the cards and their port labels in graph coordinates. */
export function graphBounds(steps: Step[], widths: NodeWidths): GraphBounds {
  if (!steps.length) return { left: 0, top: 0, right: MIN_NODE_WIDTH, bottom: MIN_NODE_HEIGHT }
  const points = steps.map((step, index) => step.position ?? position(index))
  return {
    left: Math.min(...points.map(at => at.x)) - 10,
    top: Math.min(...points.map(at => at.y)) - 6,
    right: Math.max(...points.map((at, index) => at.x + (widths.get(steps[index].id) ?? MIN_NODE_WIDTH) + 28)),
    bottom: Math.max(...points.map((at, index) => at.y + nodeHeight(steps[index]))) + 6
  }
}

/** Index predecessors and visit each step after its latest incoming rank. */
function rankedSteps({ steps, edges }: Scenario) {
  const byId = new Map(steps.map(step => [step.id, step]))
  const parents = new Map(steps.map(step => [step.id, new Set<string>()]))
  const outgoing = new Map(steps.map(step => [step.id, new Set<string>()]))
  for (const step of steps) {
    for (const port of ports(step)) {
      for (const edge of edges) {
        if (edge.source !== step.id || (edge.sourceHandle ?? 'out') !== port || !byId.has(edge.target)) continue
        outgoing.get(step.id)!.add(edge.target)
        parents.get(edge.target)!.add(step.id)
      }
    }
  }

  const pending = new Map(steps.map(step => [step.id, parents.get(step.id)!.size]))
  const order = steps.filter(step => pending.get(step.id) === 0)
    .sort((left, right) => Number(isTrigger(right.kind)) - Number(isTrigger(left.kind)))
  const ranks = new Map<string, number>()
  for (const step of order) {
    const previous = [...parents.get(step.id)!]
    ranks.set(step.id, Math.max(0, ...previous.map(id => ranks.get(id)! + 1)))
    for (const target of outgoing.get(step.id)!) {
      const left = pending.get(target)! - 1
      pending.set(target, left)
      if (!left) order.push(byId.get(target)!)
    }
  }
  return { order, parents, ranks }
}

/** Place siblings in different lanes, preferring the lane of a connected predecessor. */
function placeLanes(steps: Step[], parents: Map<string, Set<string>>, ranks: Map<string, number>, widths: NodeWidths) {
  const lanes = new Map<string, number>()
  const occupied = new Map<number, Set<number>>()
  const heights: number[] = []
  const columns: number[] = []
  for (const step of steps) {
    const rank = ranks.get(step.id)!
    const inColumn = occupied.get(rank) ?? new Set<number>()
    const predecessorLanes = [...parents.get(step.id)!].map(id => lanes.get(id)!)
    let lane = predecessorLanes.length ? Math.min(...predecessorLanes) : 0
    while (inColumn.has(lane)) lane++
    inColumn.add(lane)
    occupied.set(rank, inColumn)
    lanes.set(step.id, lane)
    heights[lane] = Math.max(heights[lane] ?? 0, nodeHeight(step))
    columns[rank] = Math.max(columns[rank] ?? 0, widths.get(step.id) ?? MIN_NODE_WIDTH)
  }

  let next = ORIGIN
  const centers = heights.map(height => {
    const center = next + height / 2
    next += height + LANE_GAP
    return center
  })
  let left = ORIGIN
  const offsets = columns.map(width => {
    const offset = left
    left += width + COLUMN_GAP
    return offset
  })
  return new Map(steps.map(step => [step.id, {
    x: offsets[ranks.get(step.id)!],
    y: Math.round(centers[lanes.get(step.id)!] - nodeHeight(step) / 2)
  }]))
}

/** Format a connected workflow left to right; wrap exceptional drafts inside the saved coordinate range. */
export function formatScenario(scenario: Scenario, widths: NodeWidths): Scenario {
  const { order, parents, ranks } = rankedSteps(scenario)
  const layout = placeLanes(order, parents, ranks, widths)
  const fits = order.length === scenario.steps.length
    && [...layout.values()].every(at => at.x <= POSITION_LIMIT && at.y <= POSITION_LIMIT)
  if (!fits) {
    const known = new Set(order)
    const rowPitch = Math.max(MIN_NODE_HEIGHT, ...scenario.steps.map(nodeHeight)) + LANE_GAP
    const count = 10
    const ordered = [...order, ...scenario.steps.filter(step => !known.has(step))]
    ordered.forEach((step, index) => layout.set(step.id, {
      x: ORIGIN + index % count * (MAX_NODE_WIDTH + COLUMN_GAP),
      y: ORIGIN + Math.floor(index / count) * rowPitch
    }))
  }
  const steps = scenario.steps.map(step => {
    const position = layout.get(step.id)!
    return step.position?.x === position.x && step.position?.y === position.y ? step : { ...step, position }
  })
  return steps.some((step, index) => step !== scenario.steps[index]) ? { ...scenario, steps } : scenario
}
