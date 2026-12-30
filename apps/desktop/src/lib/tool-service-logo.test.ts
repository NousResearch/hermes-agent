import { describe, expect, it } from 'vitest'

import { summarizeToolRun } from '@/components/assistant-ui/tool/run-summary'
import { resolveBrandIconByName } from '@/lib/brand-icon'
import { brandFor } from '@/lib/mcp-brands'
import {
  externalServiceIdentity,
  formatIntegrationRunHeadline,
  formatServiceToolLabels,
  formatServiceToolTitle,
  hermesNativeToolLabels,
  isHermesNativeTool,
  mcpToolName,
  resolveEffectiveToolNames,
  toolInputEntries,
  toolPrimaryTarget,
  toolServiceSubject
} from '@/lib/tool-service-logo'
import { mcpServerLogoKey } from '@/store/mcp-server-logos'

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
    expect(toolServiceSubject('memory', undefined)).toBeNull()
  })

  it('resolves Hermes-native session, agent, and platform tools to the Hermes mark', () => {
    expect(isHermesNativeTool('session_search')).toBe(true)
    expect(isHermesNativeTool('delegate_task')).toBe(true)
    expect(isHermesNativeTool('kanban_create')).toBe(true)
    expect(isHermesNativeTool('terminal')).toBe(false)

    expect(toolServiceSubject('session_search', undefined)).toEqual({
      hermes: true,
      name: 'hermes',
      title: 'Hermes'
    })
  })
})

describe('formatServiceToolTitle', () => {
  it('formats connector and MCP tool names cleanly in present and past tense without MCP jargon', () => {
    expect(formatServiceToolLabels('connectors__slack__send_message')).toEqual({
      done: 'Slack · Sent message',
      failed: 'Slack · Send message',
      pending: 'Slack · Sending message'
    })
    expect(formatServiceToolTitle('mcp__linear__list_issues')).toBe('Linear · Listed issues')
    expect(formatServiceToolTitle('mcp__stripe_mcp__create_invoice')).toBe('Stripe · Created invoice')
    expect(formatServiceToolTitle('connectors__slack__slack_post_message')).toBe('Slack · Posted message')
    expect(formatServiceToolTitle('mcp__acme__frobnicate_widget')).toBe('Acme · Frobnicate widget')
    expect(formatServiceToolTitle('terminal')).toBeNull()
  })

  it('provides polished human-readable labels for Hermes-native tools', () => {
    expect(hermesNativeToolLabels('session_search')).toEqual({
      done: 'Searched past chats',
      pending: 'Searching past chats'
    })
    expect(hermesNativeToolLabels('kanban_create')).toEqual({
      done: 'Created a task',
      pending: 'Creating a task'
    })
  })

  it('summarizes integration runs cleanly without mentioning MCP or connectors', () => {
    const summary = summarizeToolRun(
      [
        { result: '{"ok":true}', toolName: 'connectors__slack__send_message' },
        { result: '{"issues":[]}', toolName: 'mcp__linear__list_issues' },
        { args: { command: 'git status' }, result: '{"exit_code":0}', toolName: 'terminal' }
      ],
      false
    )

    expect(summary).toBe('Used Slack, used Linear, ran 1 command')
    expect(summary.toLowerCase()).not.toContain('mcp')
    expect(summary.toLowerCase()).not.toContain('connector')
  })

  it('extracts compact input entries, primary target hints, and integration fold headlines', () => {
    expect(
      toolInputEntries({
        channel: '#releases',
        empty: '',
        filter: { state: 'open' },
        text: 'v2.4 release checks are green'
      })
    ).toEqual([
      { key: 'channel', multiline: false, value: '#releases' },
      { key: 'filter', multiline: true, value: '{\n  "state": "open"\n}' },
      { key: 'text', multiline: false, value: 'v2.4 release checks are green' }
    ])

    expect(toolPrimaryTarget({ channel: '#releases', text: 'hello' })).toBe('#releases')
    expect(toolPrimaryTarget({ query: 'error_rate_5m' })).toBe('error_rate_5m')
    expect(toolPrimaryTarget({})).toBeNull()

    expect(formatIntegrationRunHeadline(['connectors__slack__send_message'])).toBe('Used Slack')
    expect(formatIntegrationRunHeadline(['connectors__slack__send_message', 'mcp__linear__list_issues'])).toBe(
      'Used Slack and Linear'
    )
    expect(
      formatIntegrationRunHeadline([
        'connectors__slack__send_message',
        'mcp__linear__list_issues',
        'connectors__github__list_pull_requests',
        'mcp__cloudflare__deploy_worker'
      ])
    ).toBe('Used Slack, Linear, and 2 more')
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

  it('excludes shared hosting endpoints and generic server names from brand attribution', () => {
    expect(brandFor('my-app', 'https://acme.team.workers.dev/mcp')).toBeNull()
    expect(brandFor('my-app', 'https://acme.vercel.app/mcp')).toBeNull()
    expect(brandFor('my-app', 'https://acme.github.io/mcp')).toBeNull()
    expect(brandFor('my-app', 'https://acme.pages.dev/mcp')).toBeNull()
    expect(brandFor('my-app', 'https://acme.railway.app/mcp')).toBeNull()
    expect(brandFor('dev')).toBeNull()
    expect(brandFor('pages')).toBeNull()
    expect(brandFor('workers')).toBeNull()
    expect(brandFor('my-edge-mcp', 'https://mcp.cloudflare.com/sse')).not.toBeNull()
  })

  it('resolves sanitized hyphenated MCP server names, bridged tool_call wrappers, and distinct service identities', () => {
    const servers = {
      [mcpServerLogoKey('edge-prod')]: { url: 'https://mcp.cloudflare.com/mcp' }
    }

    expect(toolServiceSubject('mcp__edge_prod__query', undefined, servers)).toEqual({
      iconUrl: undefined,
      name: 'edge_prod',
      title: 'Edge Prod',
      url: 'https://mcp.cloudflare.com/mcp'
    })

    expect(
      resolveEffectiveToolNames('tool_call', {
        hermes_tool_labels: [
          { app: 'Slack', kind: 'connector', name: 'connectors__slack__send_message', text: 'Send message' },
          { app: 'Linear', kind: 'mcp', name: 'mcp__linear__list_issues', text: 'List issues' }
        ]
      })
    ).toEqual(['connectors__slack__send_message', 'mcp__linear__list_issues'])

    expect(externalServiceIdentity('mcp__acme__run')?.key).not.toBe(
      externalServiceIdentity('mcp__acme_mcp__run')?.key
    )
    expect(formatIntegrationRunHeadline(['mcp__acme__run', 'mcp__acme_mcp__run'])).toBe('Used Acme and Acme')
  })
})
