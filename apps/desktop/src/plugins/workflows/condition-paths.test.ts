import { expect, it } from 'vitest'

import { conditionPaths } from '@hermes/shared/workflows/condition-paths'
import type { Edge, Run, Workflow } from '@hermes/shared/workflows/model'

const edges: Edge[] = [
  { source: 'trigger', target: 'normalize', sourceHandle: 'out' },
  { source: 'normalize', target: 'enrich', sourceHandle: 'out' },
  { source: 'enrich', target: 'condition', sourceHandle: 'out' },
  { source: 'trigger', target: 'unrelated', sourceHandle: 'out' }
]
const definition: Workflow = { id: 'example', name: 'Example', scenario: { version: 1, steps: [], edges } }

it('suggests paths a newly connected condition can read, including examples from a partial upstream test', () => {
  const run: Run = {
    id: 'example-run',
    created: 1,
    status: 'completed',
    source: 'test',
    definition,
    payload: { captured: true },
    nodes: {
      trigger: { status: 'done', output: { captured: true } },
      normalize: { status: 'done', output: { role: 'Engineer', 'unreadable.name': 1 } },
      enrich: { status: 'done', output: { matches: false } },
      unrelated: { status: 'done', output: { secret: 'not relevant' } }
    }
  }
  const paths = conditionPaths(
    edges,
    'condition',
    '{"sample":3}',
    {
      enrich: {
        port: 'out',
        output: { matches: true, jobs: [{ name: 'Engineer', team: null }] }
      }
    },
    run
  )
  expect(paths.get('payload.sample')).toBe('number')
  expect(paths.get('payload.captured')).toBe('boolean')
  expect(paths.get('inputs.enrich.matches')).toBe('boolean')
  expect(paths.get('inputs.enrich.jobs')).toBe('array')
  expect(paths.get('inputs.enrich.jobs.0.name')).toBe('string')
  expect(paths.get('outputs.enrich.jobs.0.team')).toBe('null')
  expect(paths.get('outputs.normalize.role')).toBe('string')
  expect(paths.has('inputs.normalize.role')).toBe(false)
  expect(paths.has('outputs.normalize.unreadable.name')).toBe(false)
  expect(paths.has('outputs.unrelated.secret')).toBe(false)
})

it('accepts in-progress payload editing and excludes the current step on a cyclic draft', () => {
  const cycle = [...edges, { source: 'condition', target: 'normalize', sourceHandle: 'true' }]
  const pins = { condition: { port: 'true', output: { self: 1 } }, enrich: { port: 'out', output: { flag: false } } }
  expect([...conditionPaths(cycle, 'condition', '{', pins).keys()]).toEqual([
    'inputs.enrich',
    'outputs.enrich',
    'inputs.enrich.flag',
    'outputs.enrich.flag'
  ])
})

it('suggests declared upstream plugin fields before the first run', () => {
  const fields = [
    { id: 'event', trigger: true, fields: { attachments: 'array', subject: 'string' } },
    { id: 'unused', trigger: true, fields: { other: 'string' } }
  ] as const

  const paths = conditionPaths(
    [{ source: 'event', target: 'check', sourceHandle: 'out' }],
    'check',
    '{}',
    {},
    undefined,
    false,
    false,
    [...fields]
  )

  expect(paths.get('payload.subject')).toBe('string')
  expect(paths.get('inputs.event.attachments')).toBe('array')
  expect(paths.has('payload.other')).toBe(false)
})
