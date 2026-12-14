import { expect, it } from 'vitest'

import { fitCamera, zoomCamera } from '@hermes/shared/workflows/canvas-camera'
import { formatScenario, graphBounds, MAX_NODE_WIDTH, nodeHeight } from '@hermes/shared/workflows/canvas-layout'
import type { Edge, Step, Workflow } from '@hermes/shared/workflows/model'

/** Create test steps with arbitrary saved positions so formatting must use topology. */
function step(id: string, kind: Step['kind'] = 'script'): Step {
  return { id, kind, config: {}, position: { x: 850, y: -250 } }
}

/** Connect steps through the normal or a named output. */
function edge(source: string, target: string, sourceHandle = 'out'): Edge {
  return { source, target, sourceHandle }
}

it('formats a chain with a branch and merge using meaningful left-to-right spacing', () => {
  const scenario: Workflow['scenario'] = {
    version: 1,
    steps: [step('merge'), step('alternate'), step('decision', 'if'), step('main'), step('trigger', 'trigger')],
    edges: [
      edge('trigger', 'decision'),
      edge('decision', 'alternate', 'false'),
      edge('decision', 'main', 'true'),
      edge('alternate', 'merge'),
      edge('main', 'merge')
    ]
  }
  const widths = new Map([
    ['decision', 240],
    ['alternate', MAX_NODE_WIDTH]
  ])
  const result = formatScenario(scenario, widths)
  const at = (id: string) => result.steps.find(item => item.id === id)!.position!
  expect(at('trigger').x).toBeLessThan(at('decision').x)
  expect(at('main').x - at('decision').x).toBeGreaterThan(240 + 40)
  expect(at('main').x).toBe(at('alternate').x)
  expect(at('alternate').y - at('main').y).toBeGreaterThan(nodeHeight(step('main')))
  expect(at('merge').x - at('main').x).toBeGreaterThan(MAX_NODE_WIDTH + 40)
  expect(at('trigger').y).toBe(at('main').y)
  expect(at('main').y).toBe(at('merge').y)
  expect(result.edges).toBe(scenario.edges)
  expect(result.steps.map(item => item.id)).toEqual(scenario.steps.map(item => item.id))
  expect(scenario.steps[0].position?.y).toBe(-250)
  expect(formatScenario(result, widths)).toEqual(result)
})

it('keeps long or cyclic drafts separated and within savable coordinates', () => {
  const steps = Array.from({ length: 80 }, (_, index) => step(`step-${index}`, index ? 'script' : 'trigger'))
  const edges = steps.slice(1).map((item, index) => edge(steps[index].id, item.id))
  for (const graphEdges of [edges, [...edges, edge('step-79', 'step-45')]]) {
    const result = formatScenario({ version: 1, steps, edges: graphEdges }, new Map())
    const positions = result.steps.map(item => item.position!)
    expect(new Set(positions.map(at => `${at.x},${at.y}`)).size).toBe(steps.length)
    expect(positions.every(at => at.x <= 10000 && at.y <= 10000)).toBe(true)
  }
})

it('centers offset content on both axes and retains the point under the zoom anchor', () => {
  const box = graphBounds(
    [step('trigger', 'trigger'), { ...step('done'), position: { x: 2200, y: 420 } }],
    new Map([['done', MAX_NODE_WIDTH]])
  )
  expect(box.right).toBeGreaterThan(2200 + MAX_NODE_WIDTH)
  const view = fitCamera(box, { width: 920, height: 680 })
  expect(view.zoom).toBeLessThan(1)
  expect(((box.left + box.right) / 2) * view.zoom + view.x).toBeCloseTo(460)
  expect(((box.top + box.bottom) / 2) * view.zoom + view.y).toBeCloseTo(340)
  const anchor = { x: 310, y: 190 }
  const zoomed = zoomCamera(view, 1.4, anchor)
  expect((anchor.x - zoomed.x) / zoomed.zoom).toBeCloseTo((anchor.x - view.x) / view.zoom)
  expect((anchor.y - zoomed.y) / zoomed.zoom).toBeCloseTo((anchor.y - view.y) / view.zoom)
})

it.each([
  { branch: 'true', bypass: 'false', side: -1 },
  { branch: 'false', bypass: 'true', side: 1 }
])('keeps the $branch branch clear of a wire that goes straight to the join', ({ branch, bypass, side }) => {
  const scenario: Workflow['scenario'] = {
    version: 1,
    steps: [step('join'), step('review', 'agent'), step('check'), step('decision', 'if'), step('trigger', 'trigger')],
    edges: [
      edge('trigger', 'decision'),
      edge('decision', 'join', bypass),
      edge('decision', 'review', branch),
      edge('review', 'check'),
      edge('check', 'join')
    ]
  }
  const widths = new Map([
    ['review', MAX_NODE_WIDTH],
    ['check', MAX_NODE_WIDTH]
  ])
  const result = formatScenario(scenario, widths)
  const at = (id: string) => result.steps.find(item => item.id === id)!.position!
  expect(at('decision').x).toBeLessThan(at('review').x)
  expect(at('review').x).toBeLessThan(at('check').x)
  expect(at('check').x).toBeLessThan(at('join').x)
  expect(at('decision').y).toBe(at('join').y)
  expect(at('review').y).toBe(at('check').y)
  expect((at('review').y - at('join').y) * side).toBeGreaterThan(nodeHeight(step('review', 'agent')))
  expect(formatScenario(result, widths)).toBe(result)
})
