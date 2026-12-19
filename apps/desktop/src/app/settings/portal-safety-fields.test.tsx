import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as GatewayStore from '@/store/gateway'
import { $shellChoice } from '@/store/shell-variant'

import { PortalSafetyFields, PortalSafetySettings } from './portal-safety-fields'

// The usage-stats switch asks the agent's backend for its answer; none is running here.
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent: vi.fn(async () => ({ enabled: false, send: false, decided: true }))
}))

// The redesign is the only shell that renders these fields.
beforeEach(() => $shellChoice.set(true))
afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

it('changes only the chosen approval field and keeps advanced controls available to deep links', () => {
  const onChange = vi.fn()
  const manage = vi.fn()
  const config = { approvals: { mode: 'smart', timeout: 300 }, security: { redact_secrets: true }, other: 'kept' }

  const props = {
    config,
    onChange,
    onManagePasswords: manage,
    fields: [
      ['approvals.mode', { type: 'select', options: ['smart', 'manual', 'off'] }],
      ['approvals.timeout', { type: 'number' }],
      ['command_allowlist', { type: 'number' }],
      ['security.redact_secrets', { type: 'boolean' }],
      ['checkpoints.enabled', { type: 'boolean' }]
    ] as Parameters<typeof PortalSafetyFields>[0]['fields']
  }

  const view = render(<PortalSafetyFields {...props} advancedOpen={false} />)
  // The command allowlist and checkpoints switch are everyday controls on the page.
  for (const id of ['setting-field-command_allowlist', 'setting-field-checkpoints.enabled']) {
    const field = view.container.querySelector(`[id="${id}"]`)
    expect(field).toBeTruthy()
    expect(field!.closest('details')).toBeNull()
  }
  const advanced = view.container.querySelector('details')!
  expect(advanced.querySelector('#setting-field-approvals\\.timeout')).toBeTruthy()
  fireEvent.click(screen.getByRole('radio', { name: /^Manual/ }))
  expect(onChange).toHaveBeenCalledWith({ ...config, approvals: { mode: 'manual', timeout: 300 } })
  expect(advanced.open).toBe(false)
  view.rerender(<PortalSafetyFields {...props} advancedOpen />)
  expect(advanced.open).toBe(true)
  view.rerender(<PortalSafetyFields {...props} advancedOpen={false} />)
  expect(advanced.open).toBe(true)
  fireEvent.click(screen.getByRole('button', { name: /Manage: Passwords/i }))
  expect(manage).toHaveBeenCalledOnce()
})

it('keeps advanced deep links visible and preserves profile scope when opening passwords', () => {
  function Location() {
    return <output aria-label="Location">{useLocation().search}</output>
  }

  const view = render(
    <MemoryRouter initialEntries={['/?tab=safety&page=approvals&field=approvals.timeout&profile=research']}>
      <PortalSafetySettings
        config={{ approvals: { timeout: 300 } }}
        fields={[['approvals.timeout', { type: 'number' }]]}
        onChange={vi.fn()}
        subpage="approvals"
      />
      <Location />
    </MemoryRouter>
  )

  expect(view.container.querySelector('details')!.open).toBe(true)
  fireEvent.click(screen.getByRole('button', { name: /Manage: Passwords/i }))
  const query = new URLSearchParams(screen.getByLabelText('Location').textContent!)
  expect(Object.fromEntries(query)).toEqual({ tab: 'vault', profile: 'research' })
})

it('carries the usage-stats switch on the one Safety page only where its host asks for it', async () => {
  const props = { config: {}, fields: [], onChange: vi.fn() }

  const global = render(
    <MemoryRouter initialEntries={['/?tab=config:safety&page=approvals']}>
      <PortalSafetySettings {...props} subpage="approvals" usageStats />
    </MemoryRouter>
  )

  expect(await screen.findByRole('switch', { name: /Share usage stats with Nous/ })).toBeTruthy()
  global.unmount()

  render(
    <MemoryRouter>
      <PortalSafetySettings {...props} />
    </MemoryRouter>
  )
  expect(screen.queryByRole('switch', { name: /Share usage stats with Nous/ })).toBeNull()
})
