import { describe, expect, it } from 'vitest'

import {
  countEnabledTools,
  isToolEnabled,
  readToolsFilter,
  setDisabledTools,
  toggleToolInServer
} from './mcp-tool-filter'

describe('readToolsFilter', () => {
  it('returns empty when no tools object', () => {
    expect(readToolsFilter({ command: 'x' })).toEqual({ exclude: undefined, include: undefined })
  })

  it('reads include/exclude and ignores non-string entries', () => {
    expect(readToolsFilter({ tools: { exclude: ['c', 2], include: ['a', 'b', null] } })).toEqual({
      exclude: ['c'],
      include: ['a', 'b']
    })
  })
})

describe('isToolEnabled', () => {
  it('enables everything with no filter', () => {
    expect(isToolEnabled({ command: 'x' }, 'anything')).toBe(true)
  })

  it('include wins over exclude', () => {
    const server = { tools: { exclude: ['a'], include: ['a'] } }
    expect(isToolEnabled(server, 'a')).toBe(true)
    expect(isToolEnabled(server, 'b')).toBe(false)
  })

  it('exclude disables listed tools', () => {
    const server = { tools: { exclude: ['b'] } }
    expect(isToolEnabled(server, 'a')).toBe(true)
    expect(isToolEnabled(server, 'b')).toBe(false)
  })

  it('empty include blocks every tool (block-all, not all-on)', () => {
    const server = { tools: { include: [] as string[] } }
    expect(isToolEnabled(server, 'a')).toBe(false)
    expect(isToolEnabled(server, 'b')).toBe(false)
    expect(countEnabledTools(server, ['a', 'b', 'c'])).toBe(0)
  })
})

describe('toggleToolInServer', () => {
  it('adds a fresh tool to a new exclude denylist when disabled', () => {
    const next = toggleToolInServer({ command: 'x' }, 'a')
    expect(next.tools).toEqual({ exclude: ['a'] })
  })

  it('re-enabling removes the tool and drops the empty exclude/tools', () => {
    const next = toggleToolInServer({ command: 'x', tools: { exclude: ['a'] } }, 'a')
    expect(next.tools).toBeUndefined()
  })

  it('respects include mode: toggling removes from include', () => {
    const next = toggleToolInServer({ tools: { include: ['a', 'b'] } }, 'a')
    expect(next.tools).toEqual({ include: ['b'] })
  })

  it('retains empty include when last include tool is toggled off', () => {
    const next = toggleToolInServer({ tools: { include: ['a'] } }, 'a')
    expect(next.tools).toEqual({ include: [] })
    expect(isToolEnabled(next, 'a')).toBe(false)
  })

  it('respects include mode: re-enabling adds back to include', () => {
    const next = toggleToolInServer({ tools: { include: ['b'] } }, 'a')
    expect(next.tools).toEqual({ include: ['b', 'a'] })
  })

  it('preserves sibling tools keys like resources/prompts', () => {
    const next = toggleToolInServer({ tools: { resources: false } }, 'a')
    expect(next.tools).toEqual({ exclude: ['a'], resources: false })
  })

  it('does not mutate the input server', () => {
    const server = { tools: { exclude: ['a'] } }
    toggleToolInServer(server, 'b')
    expect(server.tools.exclude).toEqual(['a'])
  })
})

describe('setDisabledTools', () => {
  it('keeps a stored rule for a tool the current probe did not return', () => {
    expect(setDisabledTools({ tools: { exclude: ['dangerous_tool'] } }, ['b'], ['a', 'b']).tools).toEqual({
      exclude: ['b', 'dangerous_tool']
    })

    expect(setDisabledTools({ tools: { exclude: ['dangerous_tool'] } }, [], ['a', 'b']).tools).toEqual({
      exclude: ['dangerous_tool']
    })

    expect(setDisabledTools({ tools: { include: ['a', 'rare_tool'] } }, ['b'], ['a', 'b']).tools).toEqual({
      include: ['a', 'rare_tool']
    })

    expect(setDisabledTools({ tools: { exclude: ['b'] } }, [], ['a', 'b']).tools).toBeUndefined()
  })

  it('rewrites the same on/off set in the requested mode, so only an allowlist keeps a new tool off', () => {
    const reviewed = setDisabledTools({ tools: { exclude: ['b'] } }, ['b'], ['a', 'b'], 'include')
    const automatic = setDisabledTools(reviewed, ['b'], ['a', 'b'], 'exclude')

    expect(reviewed.tools).toEqual({ include: ['a'] })
    expect(automatic.tools).toEqual({ exclude: ['b'] })

    for (const server of [reviewed, automatic]) {
      expect(isToolEnabled(server, 'a')).toBe(true)
      expect(isToolEnabled(server, 'b')).toBe(false)
    }

    expect(isToolEnabled(reviewed, 'added_later')).toBe(false)
    expect(isToolEnabled(automatic, 'added_later')).toBe(true)
  })
})

describe('glob filters', () => {
  // Same tools the backend's matches_name_filter (fnmatchcase) allows; the mode switch must not widen them.
  const discovered = ['read_x', 'delete_x', 'delete[1]', 'tag_x']

  it('reads exclude/include globs the way the backend registers them', () => {
    const server = { tools: { exclude: ['delete_*', 't?g_[!y]'] } }

    expect(discovered.filter(name => isToolEnabled(server, name))).toEqual(['read_x', 'delete[1]'])
    expect(isToolEnabled({ tools: { include: ['read_*'] } }, 'read_x')).toBe(true)
    expect(isToolEnabled({ tools: { include: ['read_*'] } }, 'Read_x')).toBe(false)
    expect(isToolEnabled({ tools: { exclude: ['delete[1'] } }, 'delete[1')).toBe(false)
  })

  it('switching to an allowlist keeps tools a personal glob blocked off', () => {
    const server = { tools: { exclude: ['delete_*'] } }
    const next = setDisabledTools(server, [], ['read_x', 'delete_x'], 'include')

    expect(next).toEqual({ tools: { include: ['read_x'] } })
    expect(isToolEnabled(next, 'delete_x')).toBe(false)
  })

  it('an allowlist glob does not turn back on a tool the user switched off', () => {
    const next = setDisabledTools({ tools: { include: ['read_*', 'export_*'] } }, ['read_y'], ['read_x', 'read_y'])

    expect(next).toEqual({ tools: { include: ['read_x', 'export_*'] } })
    expect(isToolEnabled(next, 'read_y')).toBe(false)
  })

  it('keeps a denylist glob when rewriting the denylist', () => {
    expect(setDisabledTools({ tools: { exclude: ['delete_*'] } }, ['tag_x'], discovered)).toEqual({
      tools: { exclude: ['tag_x', 'delete_*'] }
    })
  })
})

describe('countEnabledTools', () => {
  it('counts enabled tools out of a discovered list', () => {
    const server = { tools: { exclude: ['b'] } }
    expect(countEnabledTools(server, ['a', 'b', 'c'])).toBe(2)
  })
})
