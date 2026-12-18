import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as GatewayStore from '@/store/gateway'
import { requestGatewayForAgent } from '@/store/gateway'
import { $settingsScopeOverride } from '@/store/settings-scope'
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
  $settingsScopeOverride.set(null)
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
      ['security.redact_secrets', { type: 'boolean' }]
    ] as Parameters<typeof PortalSafetyFields>[0]['fields']
  }

  const view = render(<PortalSafetyFields {...props} advancedOpen={false} />)
  fireEvent.click(screen.getByRole('radio', { name: /^Manual/ }))
  expect(onChange).toHaveBeenCalledWith({ ...config, approvals: { mode: 'manual', timeout: 300 } })
  const details = view.container.querySelector('details')!
  expect(details.open).toBe(false)
  view.rerender(<PortalSafetyFields {...props} advancedOpen />)
  expect(details.open).toBe(true)
  view.rerender(<PortalSafetyFields {...props} advancedOpen={false} />)
  expect(details.open).toBe(true)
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

it('previews every mode against recent decisions only on request and never changes the mode', async () => {
  const onChange = vi.fn()
  const request = vi.mocked(requestGatewayForAgent)
  request.mockClear()

  request.mockResolvedValueOnce({
    total: 10,
    limit: 10,
    env_type: 'local',
    modes: {
      manual: { run: 2, ask: 7, block: 1, unknown: 0 },
      smart: { run: 2, ask: 0, block: 1, unknown: 7 },
      off: { run: 9, ask: 0, block: 1, unknown: 0 }
    },
    decisions: []
  })
  render(
    <PortalSafetyFields
      advancedOpen={false}
      config={{ approvals: { mode: 'smart' } }}
      fields={[['approvals.mode', { type: 'select', options: ['smart', 'manual', 'off'] }]]}
      onChange={onChange}
      onManagePasswords={vi.fn()}
    />
  )

  expect(request).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Preview' }))
  const table = await screen.findByRole('table', { name: 'Last 10 approval decisions' })
  expect(request).toHaveBeenCalledWith(null, expect.any(String), 'approvals.compare', { limit: 10 }, undefined, undefined, {
    spawnPriority: 'foreground'
  })

  const rows = [...table.querySelectorAll('tbody tr')].map(row =>
    [...row.querySelectorAll('th, td')].map(cell => cell.textContent)
  )

  expect(rows).toEqual([
    ['Manual', '2', '7', '1', '0'],
    ['Smart', '2', '0', '1', '7'],
    ['Off', '9', '0', '1', '0']
  ])
  expect(table.querySelector('tr[aria-current="true"] th')!.textContent).toBe('Smart')
  act(() => $settingsScopeOverride.set('second-profile'))
  expect(screen.queryByRole('table')).toBeNull()
  expect(request).toHaveBeenCalledTimes(1)
  expect(onChange).not.toHaveBeenCalled()
})
