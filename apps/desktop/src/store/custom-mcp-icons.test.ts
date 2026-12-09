import { beforeEach, describe, expect, it } from 'vitest'

import {
  $customMcpIcons,
  clearCustomMcpIcon,
  isSafeCustomIconUrl,
  normalizeMcpServerKey,
  setCustomMcpIcon
} from './custom-mcp-icons'

describe('custom-mcp-icons', () => {
  beforeEach(() => {
    $customMcpIcons.set({})
  })

  it('normalizes MCP server keys consistently', () => {
    expect(normalizeMcpServerKey('  My Custom Server  ')).toBe('my-custom-server')
    expect(normalizeMcpServerKey('Linear')).toBe('linear')
  })

  it('validates custom icon URLs and rejects unsafe schemes', () => {
    expect(isSafeCustomIconUrl('https://example.com/icon.svg')).toBe(true)
    expect(isSafeCustomIconUrl('http://localhost:3000/logo.png')).toBe(true)
    expect(isSafeCustomIconUrl('data:image/png;base64,iVBORw0KGgo=')).toBe(true)

    expect(isSafeCustomIconUrl('')).toBe(false)
    expect(isSafeCustomIconUrl('javascript:alert(1)')).toBe(false)
    expect(isSafeCustomIconUrl('file:///etc/passwd')).toBe(false)
    expect(isSafeCustomIconUrl('data:text/html;base64,PHNjcmlwdD4=')).toBe(false)
  })

  it('stores and clears custom MCP icons and ignores unsafe URLs', () => {
    setCustomMcpIcon('Custom API', { kind: 'emoji', value: '🚀' })
    expect($customMcpIcons.get()['custom-api']).toEqual({ kind: 'emoji', value: '🚀' })

    setCustomMcpIcon('Custom API', { kind: 'url', value: 'javascript:alert(1)' })
    expect($customMcpIcons.get()['custom-api']).toEqual({ kind: 'emoji', value: '🚀' })

    clearCustomMcpIcon('Custom API')
    expect($customMcpIcons.get()['custom-api']).toBeUndefined()
  })
})
