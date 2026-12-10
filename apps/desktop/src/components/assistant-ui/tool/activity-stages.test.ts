import { describe, expect, it } from 'vitest'

import {
  buildActivityTraceMarkdown,
  buildActivityTraceStep,
  classifyToolStage,
  extractActivityRowContext,
  extractInlineErrorReason,
  groupConsecutiveStages,
  matchesActivityQuery,
  mergeTurnActivityOverviews,
  parseMcpToolIdentity,
  stageGroupDurationS,
  stageGroupMatchesActivityControl,
  summarizeTurnActivity,
  toolMatchesActivitySearch
} from './activity-stages'
import type { ToolCallLike } from './run-summary'

describe('parseMcpToolIdentity', () => {
  it('parses connector tool names', () => {
    const id = parseMcpToolIdentity('connectors__linear__list_issues')

    expect(id).toEqual({
      action: 'list issues',
      displayName: 'Linear',
      kind: 'connector',
      server: 'linear'
    })
  })

  it('parses double-underscore MCP tool names', () => {
    const id = parseMcpToolIdentity('mcp__github__create_pull_request')

    expect(id).toEqual({
      action: 'create pull request',
      displayName: 'GitHub',
      kind: 'mcp',
      server: 'github'
    })
  })

  it('parses single-underscore MCP tool names', () => {
    const id = parseMcpToolIdentity('mcp_postgres_query')

    expect(id).toEqual({
      action: 'query',
      displayName: 'Postgres',
      kind: 'mcp',
      server: 'postgres'
    })
  })

  it('extracts canonical server slug from bridged tool_call labels', () => {
    const id = parseMcpToolIdentity('tool_call', {
      hermes_tool_labels: [
        {
          app: 'GitHub',
          kind: 'mcp',
          name: 'mcp__github__list_issues',
          text: 'List issues'
        }
      ]
    })

    expect(id).toEqual({
      action: 'list issues',
      displayName: 'GitHub',
      kind: 'mcp',
      server: 'github'
    })
  })

  it('returns null for built-in non-MCP tools', () => {
    expect(parseMcpToolIdentity('read_file')).toBeNull()
    expect(parseMcpToolIdentity('terminal')).toBeNull()
    expect(parseMcpToolIdentity('memory')).toBeNull()
  })
})

describe('classifyToolStage', () => {
  it('classifies tools into semantic stages', () => {
    expect(classifyToolStage('read_file')).toBe('explore')
    expect(classifyToolStage('search_files')).toBe('explore')
    expect(classifyToolStage('patch')).toBe('edit')
    expect(classifyToolStage('write_file')).toBe('edit')
    expect(classifyToolStage('terminal')).toBe('run')
    expect(classifyToolStage('web_search')).toBe('research')
    expect(classifyToolStage('memory')).toBe('memory')
    expect(classifyToolStage('hindsight_recall')).toBe('memory')
    expect(classifyToolStage('delegate_task')).toBe('delegate')
    expect(classifyToolStage('skill_view')).toBe('skill')
    expect(classifyToolStage('mcp__linear__list_issues')).toBe('mcp')
    expect(classifyToolStage('connectors__slack__post_message')).toBe('mcp')
  })
})

describe('groupConsecutiveStages', () => {
  it('groups consecutive calls of the same stage including multi-server MCP sequences', () => {
    const tools: ToolCallLike[] = [
      { toolCallId: '1', toolName: 'read_file', result: 'ok' },
      { toolCallId: '2', toolName: 'search_files', result: 'ok' },
      { toolCallId: '3', toolName: 'mcp__linear__list_issues', result: 'ok' },
      { toolCallId: '4', toolName: 'mcp__linear__get_issue', result: 'ok' },
      { toolCallId: '5', toolName: 'mcp__github__list_prs', result: 'err', isError: true },
      { toolCallId: '6', toolName: 'terminal' }
    ]

    const groups = groupConsecutiveStages(tools, true)

    expect(groups).toHaveLength(3)
    expect(groups[0]).toMatchObject({ stage: 'explore', startIndex: 0, endIndex: 1, live: false })
    expect(groups[1]).toMatchObject({
      stage: 'mcp',
      startIndex: 2,
      endIndex: 4,
      failedCount: 1,
      mcpIdentity: undefined,
      summary: 'Called 3 actions'
    })
    expect(groups[1]?.mcpIdentities?.map(m => m.server)).toEqual(['linear', 'github'])
    expect(groups[2]).toMatchObject({ stage: 'run', startIndex: 5, endIndex: 5, live: true })
  })

  it('preserves single-server MCP identity and title when all consecutive MCP calls share one server', () => {
    const groups = groupConsecutiveStages(
      [
        { toolCallId: '1', toolName: 'mcp__linear__list_issues', result: 'ok' },
        { toolCallId: '2', toolName: 'mcp__linear__get_issue', result: 'ok' }
      ],
      false
    )

    expect(groups).toHaveLength(1)
    expect(groups[0]).toMatchObject({
      stage: 'mcp',
      mcpIdentity: { server: 'linear', displayName: 'Linear' },
      mcpIdentities: undefined,
      summary: 'Linear · 2 actions'
    })
  })

  it('summarizes memory recalls, reflections, mixed actions, and writes distinctly', () => {
    expect(
      groupConsecutiveStages(
        [
          { toolCallId: '1', toolName: 'memory_recall', result: 'ok' },
          { toolCallId: '2', toolName: 'memory_search', result: 'ok' }
        ],
        false
      )[0]?.summary
    ).toBe('Recalled 2 memories')
    expect(
      groupConsecutiveStages(
        [
          { toolCallId: '1', toolName: 'memory_reflect', result: 'ok' },
          { toolCallId: '2', toolName: 'memory_reflect', result: 'ok' }
        ],
        false
      )[0]?.summary
    ).toBe('Reflected on 2 memories')
    expect(
      groupConsecutiveStages(
        [
          { toolCallId: '1', toolName: 'memory_recall', result: 'ok' },
          { toolCallId: '2', toolName: 'memory', result: 'ok' }
        ],
        false
      )[0]?.summary
    ).toBe('Memory · 2 actions')
    expect(
      groupConsecutiveStages(
        [
          { toolCallId: '1', toolName: 'memory', result: 'ok' },
          { toolCallId: '2', toolName: 'memory_update', result: 'ok' }
        ],
        false
      )[0]?.summary
    ).toBe('Updated 2 memories')
  })
})

describe('summarizeTurnActivity', () => {
  it('computes stage counts and failure totals', () => {
    const overview = summarizeTurnActivity([
      { toolCallId: '1', toolName: 'read_file', result: 'ok' },
      { toolCallId: '2', toolName: 'read_file', result: 'ok' },
      { toolCallId: '3', toolName: 'patch', result: 'ok' },
      { toolCallId: '4', toolName: 'memory', result: 'ok' },
      { toolCallId: '5', toolName: 'terminal', result: 'fail', isError: true }
    ])

    expect(overview.totalTools).toBe(5)
    expect(overview.failedCount).toBe(1)
    expect(overview.pills[0]).toMatchObject({ stage: 'explore', count: 2 })
    expect(overview.pills.map(s => s.stage)).toContain('memory')
  })

  it('keeps every active stage pill, counts thoughts, and marks subgrouped turns', () => {
    const overview = summarizeTurnActivity(
      [
        { toolCallId: '1', toolName: 'read_file', result: 'ok' },
        { toolCallId: '2', toolName: 'read_file', result: 'ok' },
        { toolCallId: '3', toolName: 'patch', result: 'ok' },
        { toolCallId: '4', toolName: 'memory', result: 'ok' },
        { toolCallId: '5', toolName: 'terminal', result: 'ok' },
        { toolCallId: '6', toolName: 'web_search', result: 'ok' },
        { toolCallId: '7', toolName: 'skill_view', result: 'ok' }
      ],
      2
    )

    expect(overview.pills.length).toBeGreaterThan(4)
    expect(overview.thoughtCount).toBe(2)
    expect(overview.hasSubgroups).toBe(true)
  })
})

describe('extractActivityRowContext', () => {
  it('extracts concise MCP, memory, and generic search targets without duplicating the title', () => {
    expect(extractActivityRowContext({ id: 'INF-412' }, 'Get issue', true)).toBe('INF-412')
    expect(extractActivityRowContext({ repo: 'decrux/infra', state: 'open' }, 'List pull requests', true)).toBe(
      'decrux/infra'
    )
    expect(extractActivityRowContext({ pattern: '@cloudflare/sandbox' }, 'Searched files', false)).toBe(
      '@cloudflare/sandbox'
    )
    expect(extractActivityRowContext('{"id":"INF-412"}', 'Get issue', true)).toBe('INF-412')
    expect(extractActivityRowContext({ id: 'INF-412' }, 'Get issue INF-412', true)).toBeNull()
    expect(extractActivityRowContext({ path: 'wrangler.toml' }, 'Read wrangler.toml', false)).toBeNull()
  })
})

describe('extractInlineErrorReason', () => {
  it('extracts a single-line reason from structured JSON or plain error strings', () => {
    expect(extractInlineErrorReason('{"error":"Containers API not enabled","exit_code":1}')).toBe(
      'Containers API not enabled'
    )
    expect(extractInlineErrorReason('ignored', 'Permission denied\nstack line 2')).toBe('Permission denied')
    expect(extractInlineErrorReason({ message: 'Rate limit exceeded' })).toBe('Rate limit exceeded')
  })
})

describe('stageGroupDurationS', () => {
  it('computes rounded elapsed seconds when timestamps span at least 1s', () => {
    expect(
      stageGroupDurationS([
        { toolCallId: '1', toolName: 'read_file', timestamp: 100, completedAt: 103 },
        { toolCallId: '2', toolName: 'read_file', timestamp: 104, completedAt: 109 }
      ])
    ).toBe(9)
    expect(stageGroupDurationS([{ toolCallId: '1', toolName: 'read_file' }])).toBeUndefined()
  })
})

describe('matchesActivityQuery', () => {
  it('matches multi-token queries across fields case-insensitively', () => {
    expect(matchesActivityQuery('linear inf-412', ['Get issue', 'Linear', 'INF-412'])).toBe(true)
    expect(matchesActivityQuery('linear github', ['Get issue', 'Linear', 'INF-412'])).toBe(false)
    expect(matchesActivityQuery('   ', ['anything'])).toBe(true)
  })
})

describe('buildActivityTraceMarkdown', () => {
  it('formats a readable Markdown trace with duration, stages, targets, and errors', () => {
    const md = buildActivityTraceMarkdown(
      48,
      {
        failedCount: 1,
        pills: [
          { count: 2, label: '2 connected', stage: 'mcp' },
          { count: 1, label: '1 ran', stage: 'run' }
        ],
        totalTools: 3
      },
      [
        { context: 'INF-412', provider: 'Linear', title: 'Get issue' },
        { error: 'Containers API not enabled', title: 'Ran wrangler containers list' }
      ]
    )

    expect(md).toContain('### Activity Log (48s · 3 steps · 1 failed)')
    expect(md).toContain('Stages: 2 connected · 1 ran')
    expect(md).toContain('- [✓] Get issue `INF-412` (Linear)')
    expect(md).toContain('- [x] Ran wrangler containers list — Error: Containers API not enabled')
  })

  it('marks reasonless failed steps failed and includes thought count in the meta header', () => {
    const md = buildActivityTraceMarkdown(12, { failedCount: 1, pills: [], thoughtCount: 2, totalTools: 1 }, [
      { failed: true, error: null, title: 'List issues' }
    ])

    expect(md).toContain('### Activity Log (12s · 1 step · 1 failed · 2 thoughts)')
    expect(md).toContain('- [x] List issues')
    expect(md).not.toContain('Error: null')
  })
})

describe('buildActivityTraceStep', () => {
  it('marks a failed tool part failed even when no inline error reason is parseable', () => {
    expect(
      buildActivityTraceStep({ isError: true, result: '', toolCallId: '1', toolName: 'terminal', type: 'tool-call' })
    ).toMatchObject({ failed: true, error: null })
  })

  it('includes the built-in memory target in the trace provider', () => {
    expect(
      buildActivityTraceStep({
        args: { action: 'add', target: 'memory' },
        result: 'ok',
        toolCallId: '1',
        toolName: 'memory',
        type: 'tool-call'
      })
    ).toMatchObject({ provider: 'Built-in · MEMORY.md' })
  })
})

describe('activity search matching', () => {
  it('matches stage names and labels on individual tool rows', () => {
    const input = { args: {}, rawToolName: 'patch', stage: 'edit' as const, title: 'patch' }

    expect(toolMatchesActivitySearch('edit', input)).toBe(true)
    expect(toolMatchesActivitySearch('edited', input)).toBe(true)
    expect(toolMatchesActivitySearch('research', input)).toBe(false)
  })

  it('requires a child row match instead of a subgroup header-only search match', () => {
    const group = groupConsecutiveStages(
      [
        { toolCallId: '1', toolName: 'read_file', result: 'ok' },
        { toolCallId: '2', toolName: 'read_file', result: 'ok' }
      ],
      false
    )[0]!

    expect(group.summary).toBe('Explored 2 files')
    expect(stageGroupMatchesActivityControl(group, null, '2')).toBe(false)
    expect(stageGroupMatchesActivityControl(group, null, 'explored')).toBe(true)
    expect(stageGroupMatchesActivityControl(group, null, 'read')).toBe(true)
  })
})

describe('mergeTurnActivityOverviews', () => {
  it('merges stage counts, failures, thoughts, totals, and subgroup state across stretches', () => {
    const merged = mergeTurnActivityOverviews([
      {
        failedCount: 1,
        hasSubgroups: true,
        pills: [
          { count: 2, label: '2 explored', stage: 'explore' },
          { count: 1, label: '1 ran', stage: 'run' }
        ],
        thoughtCount: 1,
        totalTools: 3
      },
      {
        failedCount: 0,
        pills: [
          { count: 1, label: '1 explored', stage: 'explore' },
          { count: 2, label: '2 memory', stage: 'memory' }
        ],
        thoughtCount: 2,
        totalTools: 3
      }
    ])

    expect(merged).toMatchObject({ failedCount: 1, hasSubgroups: true, thoughtCount: 3, totalTools: 6 })
    expect(merged?.pills).toEqual([
      { count: 3, label: '3 explored', stage: 'explore' },
      { count: 1, label: '1 ran', stage: 'run' },
      { count: 2, label: '2 memory', stage: 'memory' }
    ])
  })
})
