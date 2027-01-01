// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { filterStdioSections, useMcpLogLines } from './mcp-logs'

const scope = vi.hoisted(() => ({ owner: 'first' }))
vi.mock('@/store/profile', async () => ({ $activeGatewayProfile: (await import('nanostores')).atom('a') }))
vi.mock('../../settings/profile-scope', () => ({ useSettingsOwner: () => scope.owner }))
vi.mock('@/lib/completion-poll', () => ({ startCompletionPoll: () => () => {} }))

describe('filterStdioSections', () => {
  it('splits mcp-stderr.log by server for stamped and older banner lines', () => {
    const lines = [
      "===== [2026-09-27 09:00:00] starting MCP server 'fs' =====",
      'old fs output',
      "2026-09-28 13:18:46,062 ===== starting MCP server 'git' =====",
      '2026-09-28 13:18:46,100 git output',
      "2026-09-28 13:18:47,000 ===== starting MCP server 'fs' =====",
      '2026-09-28 13:18:47,050 new fs output'
    ]

    expect(filterStdioSections(lines, 'fs')).toEqual([lines[0], lines[1], lines[4], lines[5]])
    expect(filterStdioSections(lines, 'git')).toEqual([lines[2], lines[3]])
  })
})

it('uses a different clipboard identity for each settings owner and active profile', async () => {
  const { $activeGatewayProfile } = await import('@/store/profile')
  const { result, rerender, unmount } = renderHook(() => useMcpLogLines('server', 'agent'))
  const initial = result.current.sourceKey
  rerender()
  expect(result.current.sourceKey).toEqual(initial)
  scope.owner = 'second'
  rerender()
  const changed = result.current.sourceKey
  expect(changed).not.toEqual(initial)
  act(() => $activeGatewayProfile.set('b'))
  expect(result.current.sourceKey).not.toEqual(changed)
  unmount()
})
