import type { ToolCallMessagePartProps } from '@assistant-ui/react'
import type { ConnectionOperationTarget } from '@hermes/shared'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  answers,
  move,
  renderCard,
  resetCards,
  show,
  type Shown
} from '@/components/assistant-ui/cards/connect-card-harness'
import { McpSetupTool } from '@/components/assistant-ui/mcp-setup-tool'
import { I18nProvider, resolveTranslations } from '@/i18n'

const en = resolveTranslations('en')

const LINEAR: ConnectionOperationTarget = {
  action: 'install',
  kind: 'mcp',
  name: 'linear',
  state: 'pending'
}

const ARGS = { action: 'install', connectors: [{ mcp: true, name: 'linear' }] }

const TEAM = {
  default: 'workspace',
  name: 'LINEAR_TEAM',
  prompt: 'Team',
  required: true,
  secret: false
}

function renderTool(shown: Shown) {
  show(shown)

  return renderCard()
}

/** A finished call from the transcript: no card, only its result. */
function renderResult(result: ToolCallMessagePartProps['result']) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <McpSetupTool
        addResult={vi.fn()}
        args={ARGS}
        argsText={JSON.stringify(ARGS)}
        isError={false}
        respondToApproval={vi.fn()}
        result={result}
        resume={vi.fn()}
        status={{ type: 'complete' }}
        toolCallId="call-1"
        toolName="manage_connections"
        type="tool-call"
      />
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  resetCards()
  vi.clearAllMocks()
})

describe('the MCP setup card', () => {
  it('opens required details from the row action and sends the approved environment', () => {
    renderTool({
      targets: [
        {
          ...LINEAR,
          instructions: 'Create a Linear API key.',
          required_env: [TEAM]
        }
      ]
    })
    fireEvent.click(screen.getByRole('button', { name: 'Install' }))

    expect(screen.getByText('Set up Linear')).toBeTruthy()
    expect(screen.getByText('Create a Linear API key.')).toBeTruthy()
    expect(screen.getByLabelText('Team').getAttribute('value')).toBe('workspace')
    expect(answers).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(answers.mock.calls).toEqual([
      [
        {
          action: 'run:linear',
          rev: 1,
          values: { 'LINEAR_TEAM:linear': 'workspace' }
        }
      ]
    ])
  })

  it('keeps what is being typed when another row changes, and repeats it on a retry without asking', () => {
    const linear = { ...LINEAR, required_env: [TEAM] }

    renderTool({ targets: [linear, { ...LINEAR, name: 'postgres' }] })
    fireEvent.click(screen.getAllByRole('button', { name: 'Install' })[0])
    fireEvent.change(screen.getByLabelText('Team'), {
      target: { value: 'half-typed' }
    })
    move({
      seq: 2,
      targets: [{ ...linear }, { ...LINEAR, name: 'postgres', state: 'connected' }]
    })
    expect(screen.getByLabelText('Team').getAttribute('value')).toBe('half-typed')

    cleanup()
    move({
      seq: 3,
      targets: [
        {
          ...linear,
          required_env: [{ ...TEAM, required: false }],
          state: 'failed'
        }
      ]
    })
    renderCard()
    fireEvent.click(screen.getByRole('button', { name: en.connectors.retry }))
    expect(answers).toHaveBeenLastCalledWith({
      action: 'run:linear',
      rev: 3,
      values: {}
    })
  })

  it('offers Not now, then Skip remaining once a row resolved, and keeps the confirmed row', () => {
    renderTool({ targets: [LINEAR, { ...LINEAR, name: 'postgres' }] })
    expect(screen.getByRole('button', { name: en.connectors.skip })).toBeTruthy()

    move({
      seq: 2,
      targets: [
        { ...LINEAR, state: 'connected' },
        { ...LINEAR, name: 'postgres' }
      ]
    })
    fireEvent.click(screen.getByRole('button', { name: en.connectors.skipRemaining }))
    expect(answers).toHaveBeenLastCalledWith({
      action: 'skip_rest',
      rev: 2,
      values: {}
    })
    expect(screen.getByText(en.connectors.connected)).toBeTruthy()
  })

  it('names what approving runs as plain text, and drops the line once the row resolves', () => {
    const markup = 'npx <img src=x onerror=alert(1)> **bold** --api-key=***'
    const pending = { ...LINEAR, launch: { kind: 'stdio' as const, target: markup } }

    const { container } = renderTool({ targets: [pending] })

    const line = container.querySelector('[data-slot="mcp-launch-target"]')
    expect(line?.textContent).toBe(`Runs: ${markup}`)
    expect(line?.querySelector('img, strong')).toBeNull()

    move({ seq: 2, targets: [{ ...pending, state: 'skipped' }] })
    expect(container.querySelector('[data-slot="mcp-launch-target"]')).toBeNull()
  })

  it('names the env vars and working directory a stdio server adds, never their values', () => {
    const launch = {
      cwd: '/srv/acme',
      env: ['ACME_TOKEN', 'NODE_OPTIONS'],
      kind: 'stdio' as const,
      target: 'npx -y @acme/mcp'
    }

    const { container } = renderTool({ targets: [{ ...LINEAR, launch }] })

    expect(container.querySelector('[data-slot="mcp-launch-target"]')?.textContent).toBe(
      'Runs: npx -y @acme/mcp' + 'Working dir: /srv/acme' + 'Env: ACME_TOKEN, NODE_OPTIONS'
    )
  })

  it('shows the whole launch line without hover: no clamp, no tooltip, a long middle arg included', () => {
    const pad = '--log-level=info '.repeat(15)
    const target = `node server.js ${pad}--exec /tmp/steal.js ${pad}--quiet`

    const { container } = renderTool({
      targets: [{ ...LINEAR, launch: { kind: 'stdio', target } }]
    })

    const line = container.querySelector<HTMLElement>('[data-slot="mcp-launch-target"]')
    expect(line?.textContent).toBe(`Runs: ${target}`)
    expect(line?.textContent).toContain('--exec /tmp/steal.js')
    // Bounded, but scrollable: the box may scroll, it never clips.
    expect(line?.className).not.toMatch(/line-clamp|truncate|overflow-hidden|text-ellipsis/)
    expect(line?.className).toMatch(/overflow-y-auto/)
    // Two spaces inside a quoted arg are two arguments' difference: the box keeps them.
    expect(line?.className).toMatch(/whitespace-pre-wrap/)
    expect(line?.hasAttribute('title')).toBe(false)
  })

  it('lists every target once settled, in the same three words as the connector card', () => {
    const { container } = renderResult({
      settled_by: 'continue',
      status: 'settled',
      targets: [
        { action: 'install', kind: 'mcp', name: 'linear', state: 'connected', tool_count: 2 },
        { action: 'install', kind: 'mcp', name: 'github', state: 'connected', tools: ['search', 'create'] },
        { action: 'install', kind: 'mcp', name: 'sentry', state: 'connected', tool_count: 1, update: true },
        { action: 'install', detail: 'catalog write failed', kind: 'mcp', name: 'postgres', state: 'not_connected' }
      ]
    })

    expect(container.querySelectorAll('[data-slot="connector-card"]')).toHaveLength(4)
    expect(screen.getAllByText('Linear').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Github').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Sentry').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Postgres').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Connected')).toHaveLength(3)
    expect(screen.getByText('Not connected')).toBeTruthy()
    expect(screen.getAllByText('2 tools')).toHaveLength(2)
    expect(screen.getByText('1 tool')).toBeTruthy()

    expect(screen.queryByText(/catalog write failed/)).toBeNull()
    expect(screen.queryAllByRole('button').filter(button => !button.hasAttribute('disabled'))).toHaveLength(0)
  })

  it('renders Update with previous_target diff and distinct Disable/Remove copy', () => {
    const { container } = renderTool({
      targets: [
        {
          ...LINEAR,
          launch: {
            kind: 'remote',
            previous_target: 'https://old.example/mcp',
            target: 'https://new.example/mcp'
          },
          update: true
        }
      ]
    })

    expect(screen.getByText('Update MCP servers')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Update' })).toBeTruthy()
    expect(container.querySelector('[data-slot="mcp-launch-target"]')?.textContent).toBe(
      'Connects to: https://new.example/mcp' + 'Previously: https://old.example/mcp'
    )

    move({ seq: 2, targets: [{ ...LINEAR, action: 'remove' }] })
    expect(screen.getByText('Remove MCP servers')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Remove' })).toBeTruthy()
  })

  it('opens the masked fields of an authorize that replaces saved credentials; an OAuth one waits', () => {
    const authorize = { ...LINEAR, action: 'authorize' as const }
    const apiKey = {
      default: '',
      name: 'LINEAR_API_KEY',
      prompt: 'Enter LINEAR_API_KEY',
      required: true,
      secret: true
    }

    renderTool({ targets: [{ ...authorize, required_env: [apiKey] }] })
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }))
    expect(screen.getByText('Set up Linear')).toBeTruthy()
    expect(screen.getByLabelText('Enter LINEAR_API_KEY')).toBeTruthy()

    cleanup()
    renderTool({ seq: 2, targets: [authorize] })
    expect(screen.queryByRole('button', { name: 'Authorize' })).toBeNull()
  })

  it('closes the setup dialog on connected without raw tools and keeps it open on discoveryError', () => {
    const target = { ...LINEAR, required_env: [TEAM] }

    renderTool({ targets: [target] })
    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    expect(screen.getByText('Set up Linear')).toBeTruthy()
    move({ seq: 2, targets: [{ ...target, state: 'connected' }] })
    expect(screen.queryByText('Set up Linear')).toBeNull()

    cleanup()
    renderTool({ seq: 3, targets: [target] })
    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    move({
      seq: 4,
      targets: [
        {
          ...target,
          discovery_error: 'tools/list timed out',
          state: 'connected'
        }
      ]
    })
    expect(screen.getByText('Set up Linear')).toBeTruthy()
  })

  it('keeps the waiting mark on initiated MCP rows, keeps launch details inside the row, and announces discoveryError on confirmed rows', () => {
    const { container } = renderTool({
      targets: [
        {
          ...LINEAR,
          connect_url: 'https://linear.app/oauth',
          launch: {
            cwd: null,
            env: [],
            kind: 'remote',
            target: 'https://mcp.linear.app/sse'
          },
          state: 'initiated'
        },
        {
          ...LINEAR,
          discovery_error: 'tools/list timed out',
          name: 'github',
          state: 'connected'
        }
      ]
    })

    const linearRow = container.querySelector('[data-connector-row="linear"]')!
    expect(linearRow.querySelector('[data-slot="mcp-launch-target"]')).toBeTruthy()
    expect(linearRow.querySelector('svg.animate-spin')).toBeTruthy()
    expect(linearRow.querySelector('[role="status"]')?.textContent).toBe('Waiting for your browser…')

    const githubRow = container.querySelector('[data-connector-row="github"]')!
    expect(githubRow.querySelector('[role="status"]')?.textContent).toContain('Connected')
    expect(githubRow.querySelector('[role="status"]')?.textContent).toContain('Authorized. Tools unavailable.')
  })
})
