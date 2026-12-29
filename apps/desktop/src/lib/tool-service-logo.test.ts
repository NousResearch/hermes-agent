import { describe, expect, it } from 'vitest'

import { resolveBrandIconByName } from '@/lib/brand-icon'
import { brandFor } from '@/lib/mcp-brands'
import { mcpToolName, toolServiceSubject } from '@/lib/tool-service-logo'

describe('mcpToolName', () => {
  it('parses server and action from mcp__<server>__<tool>', () => {
    expect(mcpToolName('mcp__linear__list_issues')).toEqual({
      action: 'list issues',
      server: 'linear'
    })
    expect(mcpToolName('mcp__better-stack__query_logs')).toEqual({
      action: 'query logs',
      server: 'better-stack'
    })
  })

  it('returns null for non-MCP tool names', () => {
    expect(mcpToolName('terminal')).toBeNull()
    expect(mcpToolName('connectors__slack__send_message')).toBeNull()
    expect(mcpToolName('mcp__only_two_parts')).toBeNull()
  })
})

describe('toolServiceSubject', () => {
  it('resolves hosted connector calls with vendor logo URL', () => {
    expect(toolServiceSubject('connectors__slack__send_message', undefined)).toEqual({
      iconUrl: 'https://logos.composio.dev/api/slack',
      name: 'slack',
      title: 'Slack'
    })
  })

  it('resolves bridged tool_call batches via innerToolName', () => {
    expect(toolServiceSubject('Slack · send message', 'connectors__slack__send_message')).toEqual({
      iconUrl: 'https://logos.composio.dev/api/slack',
      name: 'slack',
      title: 'Slack'
    })
  })

  it('resolves plain MCP calls and attaches configured server URL and advertised icon', () => {
    const servers = {
      betterstack: {
        iconUrl: 'data:image/png;base64,iVBOR',
        url: 'https://mcp.betterstack.com/mcp'
      }
    }

    expect(toolServiceSubject('Betterstack · query', 'mcp__betterstack__query', servers)).toEqual({
      iconUrl: 'data:image/png;base64,iVBOR',
      name: 'betterstack',
      title: 'Betterstack',
      url: 'https://mcp.betterstack.com/mcp'
    })
  })

  it('returns null for built-in local tools', () => {
    expect(toolServiceSubject('terminal', undefined)).toBeNull()
    expect(toolServiceSubject('read_file', 'read_file')).toBeNull()
    expect(toolServiceSubject('web_search', undefined)).toBeNull()
  })
})

describe('unified brandFor lookup', () => {
  it('keeps curated brands with their configured colors and monochrome flags', () => {
    const slack = brandFor('slack')
    expect(slack).not.toBeNull()
    expect(slack?.color).toBe('#4A154B')

    const github = brandFor('github')
    expect(github?.monochrome).toBe(true)
  })

  it('resolves popular services from brand-icon by URL hostname', () => {
    const cf = brandFor('my-edge-mcp', 'https://mcp.cloudflare.com/sse')
    expect(cf).not.toBeNull()
    expect(cf?.monochrome).toBe(true)
  })

  it('resolves popular services from brand-icon by exact server name', () => {
    expect(brandFor('cloudflare')).not.toBeNull()
    expect(brandFor('grafana')).not.toBeNull()
    expect(brandFor('trello')).not.toBeNull()
    expect(brandFor('shopify')).not.toBeNull()
  })

  it('does not false-match 1-2 char domain stems or unknown internal names', () => {
    expect(resolveBrandIconByName('x')).toBeNull()
    expect(resolveBrandIconByName('go')).toBeNull()
    expect(brandFor('x')).toBeNull()
    expect(brandFor('my-internal-daemon')).toBeNull()
  })
})
