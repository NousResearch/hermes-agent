import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ConnectorCard, ConnectorRow, type ConnectorRowProps, ConnectorSummary } from './connector-card'
import { connectorLogoSource } from './connector-logo'
import { SetupFormDialog } from './setup-form-dialog'

afterEach(cleanup)

const LINEAR = { homepage: 'https://linear.app', name: 'linear', title: 'Linear' }

function renderRow(overrides: Partial<ConnectorRowProps> = {}) {
  return render(
    <ConnectorCard title="Connect your apps">
      <ConnectorRow connector={LINEAR} mark="none" markLabel="Not connected" {...overrides} />
    </ConnectorCard>
  )
}

describe('a row in the card', () => {
  it('says how it stands through the mark, so the verb never has to', () => {
    renderRow({
      action: { label: 'Connect', onClick: vi.fn() },
      cue: 'Waiting for your browser…',
      mark: 'waiting',
      markLabel: 'Waiting for your browser…'
    })

    const announced = screen.getByRole('status')

    // A row that flips while the user reads the card has to be heard, not just seen.
    expect(announced.getAttribute('aria-live')).toBe('polite')
    // The cue repeats the mark's own word here; it is announced once.
    expect(announced.textContent).toBe('Waiting for your browser…')
    expect(screen.getByRole('button', { name: 'Connect' }).hasAttribute('disabled')).toBe(false)
  })

  it('holds its verb while it runs', () => {
    renderRow({ action: { busy: true, label: 'Try again', onClick: vi.fn() } })

    const button = screen.getByRole('button')

    expect(button.getAttribute('aria-busy')).toBe('true')
    expect(button.hasAttribute('disabled')).toBe(true)
  })

  it('has nothing to press once it is done', () => {
    renderRow({ mark: 'connected', markLabel: 'Connected' })

    expect(screen.queryAllByRole('button')).toHaveLength(0)
    expect(screen.getByRole('status').textContent).toBe('Connected')
  })

  it('has no resting mark: an unanswered row offers one action, never an empty circle or checkbox', () => {
    renderRow({ action: { label: 'Connect', onClick: vi.fn() }, mark: 'none' })

    const status = screen.getByRole('status')

    expect(status.querySelector('svg')).toBeNull()
    expect(status.textContent).toBe('Not connected')
  })

  it('confirms Connected with the 16px Pixelarticons check immediately before Connected, in success ink', () => {
    renderRow({ mark: 'connected', markLabel: 'Connected' })

    const status = screen.getByRole('status')
    const mark = status.querySelector('[data-pixel-icon="check"]')

    expect(mark).toBeTruthy()
    expect(mark?.getAttribute('aria-hidden')).toBe('true')
    expect(mark?.getAttribute('class')).toContain('size-4')
    expect(mark?.getAttribute('class')).toContain('text-ds-success')
    expect(mark?.nextElementSibling?.textContent).toBe('Connected')
  })

  it('marks a failure in danger ink, distinct from a pending or retry row', () => {
    const { container } = renderRow({
      action: { label: 'Try again', onClick: vi.fn() },
      mark: 'failed',
      markLabel: 'Could not connect'
    })

    const row = container.querySelector('[data-connector-row="linear"]')
    const mark = row?.querySelector('svg.text-ds-danger')

    expect(mark).toBeTruthy()
    expect(screen.getByRole('status').textContent).toBe('Could not connect')
  })
})

describe('credentials under a row', () => {
  const fields = [
    { default: 'https://api.linear.app', name: 'LINEAR_URL', prompt: 'API URL', required: true, secret: false },
    { default: '', name: 'LINEAR_API_KEY', prompt: 'API key', required: true, secret: true }
  ]

  const copy = {
    cancel: 'Cancel',
    connect: 'Connect',
    openInBrowser: 'Open in browser',
    setup: (server: string) => `Set up ${server}`
  }

  it('renders plain and masked inputs, prefills plain defaults, and reports the complete draft', () => {
    const onConnect = vi.fn()

    render(
      <SetupFormDialog
        copy={copy}
        fields={fields}
        onCancel={vi.fn()}
        onConnect={onConnect}
        onOpenBrowser={vi.fn()}
        open
        pending={false}
        server="Linear"
        status="pending"
      />
    )

    const plain = screen.getByLabelText('API URL')
    const secret = screen.getByLabelText('API key')

    expect(plain.getAttribute('type')).toBe('text')
    expect(plain.getAttribute('value')).toBe('https://api.linear.app')
    expect(secret.getAttribute('type')).toBe('password')
    fireEvent.change(secret, { target: { value: 'lin_abc' } })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(onConnect).toHaveBeenCalledWith({ LINEAR_API_KEY: 'lin_abc', LINEAR_URL: 'https://api.linear.app' })
  })
})

describe('where a mark is read from', () => {
  it('prefers the product site over the endpoint it talks to', () => {
    expect(
      connectorLogoSource({ homepage: 'https://linear.app', name: 'linear', url: 'https://mcp.linear.app/sse' })
    ).toBe('https://linear.app')
  })

  it('falls back to the endpoint, then to the docs', () => {
    expect(connectorLogoSource({ name: 'linear', url: 'https://mcp.linear.app/sse' })).toBe('https://mcp.linear.app')
    expect(connectorLogoSource({ docs: 'https://docs.stripe.com/x', name: 'stripe' })).toBe('https://docs.stripe.com')
  })

  it('reads the origin, never the path, so an endpoint is not fetched just to draw a logo', () => {
    expect(connectorLogoSource({ name: 'acme', url: 'https://acme.test/deep/mcp?token=1' })).toBe('https://acme.test')
  })

  it('refuses a code host, because a bridge published on GitHub is not GitHub', () => {
    expect(connectorLogoSource({ name: 'n8n-bridge', url: 'https://github.com/someone/n8n-mcp' })).toBe('')
  })

  it('refuses a private host, which has no logo to find and should not be named aloud', () => {
    expect(connectorLogoSource({ name: 'unreal-engine', url: 'http://127.0.0.1:8000/mcp' })).toBe('')
  })

  it('shrugs at something that is not a URL at all', () => {
    expect(connectorLogoSource({ docs: 'see the README', name: 'local' })).toBe('')
  })
})

describe('a settled connector row', () => {
  it('tints only the connected status word and keeps detail neutral with no badge icon', () => {
    const { container, getByText } = render(
      <ConnectorSummary connector={LINEAR} detail="3 tools" status="Connected" tone="ok" />
    )

    expect(container.querySelector('[data-pixel-icon="check"]')).toBeNull()
    expect(getByText('Connected').getAttribute('class')).toContain('text-ds-success')
    expect(getByText('3 tools').getAttribute('class')).not.toContain('text-ds-success')
  })

  it('keeps non-ok statuses neutral without success tint or badge icon', () => {
    const { container, getByText } = render(<ConnectorSummary connector={LINEAR} status="Not connected" />)

    expect(container.querySelector('[data-pixel-icon="check"]')).toBeNull()
    expect(getByText('Not connected').getAttribute('class')).not.toContain('text-ds-success')
  })
})
