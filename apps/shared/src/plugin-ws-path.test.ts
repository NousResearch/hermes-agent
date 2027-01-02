import { describe, expect, it } from 'vitest'

import { pluginWsPath } from './plugin-ws-path'

describe('pluginWsPath', () => {
  it('normalizes valid plugin paths and preserves query strings', () => {
    expect(pluginWsPath('kanban', '/events?board=a/../b')).toBe('/api/plugins/kanban/events?board=a/../b')
    expect(pluginWsPath('kanban', '/boards/b%20c/events?q=%2e%2e%2f')).toBe(
      '/api/plugins/kanban/boards/b%20c/events?q=%2e%2e%2f'
    )
  })

  it('rejects invalid plugin ids', () => {
    for (const id of ['', '../ws', 'a/b', 'a..b', '.hidden', null, 42]) {
      expect(() => pluginWsPath(id, '/events')).toThrow('Invalid plugin id')
    }
  })

  it('rejects traversal, encoded dot/slash/backslash segments, and double encoding', () => {
    for (const bad of [
      'events',
      '/../ws',
      '/./events',
      '/%2e%2e/ws',
      '/a/%2e/b',
      '/%2f/ws',
      '/%5c/ws',
      '/%252e%252e/ws',
      '/%ZZ/events',
      '/events#frag',
      '/events\\ws'
    ]) {
      expect(() => pluginWsPath('kanban', bad), bad).toThrow('Invalid plugin socket path')
    }
  })
})
