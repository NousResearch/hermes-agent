import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { Field } from '@/components/ui/field'
import { en } from '@/i18n/en'

import { DeliverCheckboxes } from './index'

afterEach(cleanup)

// Regression for the delivery-target group losing its accessible name: `Field`
// renders the visible label as `<label htmlFor>`, which only associates with
// labelable elements (input, select, ...) — not a `div[role="group"]`. The
// group must pick up the label via `aria-labelledby` instead.
describe('DeliverCheckboxes accessible name', () => {
  it('exposes the Field label as the group name', () => {
    render(
      <Field htmlFor="cron-deliver" label={en.cron.deliverLabel}>
        <DeliverCheckboxes
          c={en.cron}
          id="cron-deliver"
          onChange={() => {}}
          targets={[{ home_env_var: null, home_target_set: true, id: 'local', name: 'This desktop' }]}
          value="local"
        />
      </Field>
    )

    expect(screen.getByRole('group', { name: en.cron.deliverLabel })).toBeTruthy()
  })
})

it('names a bot-chat target as the scheduler reports it', () => {
  render(
    <DeliverCheckboxes
      c={en.cron}
      id="cron-deliver"
      onChange={() => {}}
      targets={[{ home_env_var: null, home_target_set: true, id: 'bot-chat:ops', name: 'Bot Chat (ops)' }]}
      value="bot-chat:ops"
    />
  )

  expect(screen.getByText('Bot Chat (ops)')).toBeTruthy()
})

// The Inbox files a run's own session; a script-only job writes none, so the backend refuses the
// pair (#166753). Offer it to agent jobs only, but never drop a route the job already has.
describe('the Inbox target', () => {
  const targets = [
    { home_env_var: null, home_target_set: true, id: 'local', name: 'Local (save only)' },
    { home_env_var: null, home_target_set: true, id: 'inbox', name: 'Inbox' }
  ]

  it('is offered to an agent job', () => {
    render(<DeliverCheckboxes c={en.cron} id="cron-deliver" onChange={() => {}} targets={targets} value="local" />)

    expect(screen.getByRole('checkbox', { name: 'Inbox' })).toBeTruthy()
  })

  it('is not offered to a script-only job', () => {
    render(
      <DeliverCheckboxes
        c={en.cron}
        id="cron-deliver"
        onChange={() => {}}
        scriptOnly
        targets={targets}
        value="local"
      />
    )

    expect(screen.getByRole('checkbox', { name: 'This desktop' })).toBeTruthy()
    expect(screen.queryByRole('checkbox', { name: 'Inbox' })).toBeNull()
  })

  it('stays listed on a script-only job that already delivers there, so it can be unchecked', () => {
    render(
      <DeliverCheckboxes
        c={en.cron}
        id="cron-deliver"
        onChange={() => {}}
        scriptOnly
        targets={targets}
        value="local,inbox"
      />
    )

    expect(screen.getByRole('checkbox', { name: 'Inbox' })).toBeTruthy()
  })
})
