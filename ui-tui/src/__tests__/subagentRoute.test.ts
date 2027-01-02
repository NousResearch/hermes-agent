import { describe, expect, it } from 'vitest'

import { mergeAgentRoster } from '../app/agentRoster.js'
import { agentRouteLabel, buildAgentRows, fitRoute } from '../lib/agentRows.js'
import type { SubagentProgress } from '../types.js'

const agent = (over: Partial<SubagentProgress> = {}): SubagentProgress => ({
  depth: 0,
  goal: 'count the files',
  id: 'sa-0-abcdef',
  index: 0,
  notes: [],
  parentId: null,
  status: 'running',
  taskCount: 1,
  thinking: [],
  toolCount: 0,
  tools: [],
  ...over
})

describe('per-task subagent model in the TUI', () => {
  it('labels a subagent with its model and reasoning effort', () => {
    expect(agentRouteLabel({ model: 'claude-haiku-5-5', reasoningEffort: 'low' })).toBe('claude-haiku-5-5 · low')
    expect(agentRouteLabel({ model: 'anthropic/claude-haiku-5-5' })).toBe('claude-haiku-5-5')
    expect(agentRouteLabel({})).toBe('')
  })

  it('gives way before the task name does', () => {
    const route = 'claude-haiku-5-5-extended-context-preview · low'

    expect(fitRoute(route, 'count the files', 80)).toBe(route)
    expect(fitRoute(route, 'count the files', 40)).toMatch(/…$/)
    expect(fitRoute(route, 'count the files', 24)).toBe('')
  })

  it('carries the route onto the docked panel row', () => {
    const { rows } = buildAgentRows(
      [agent({ model: 'claude-haiku-5-5', provider: 'anthropic', reasoningEffort: 'xhigh' })],
      [],
      Date.now()
    )

    expect(rows[0]?.route).toBe('claude-haiku-5-5 · xhigh')
  })

  it('hydrates provider and effort from a subagent.list snapshot', () => {
    const [row] = mergeAgentRoster([], {
      subagents: [
        {
          depth: 0,
          goal: 'g',
          model: 'gpt-6-luna',
          provider: 'openai-codex',
          reasoning_effort: 'minimal',
          status: 'running',
          subagent_id: 'sa-0-1'
        }
      ]
    } as never)

    expect([row?.model, row?.provider, row?.reasoningEffort]).toEqual(['gpt-6-luna', 'openai-codex', 'minimal'])
  })
})
