// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { SmsLimits } from './sms-limits'

const read = vi.hoisted(() => vi.fn())
const save = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', () => ({
  getHermesConfigRecord: read,
  retainConfigReadOrigin: (next: object) => next,
  saveHermesConfigRecord: save
}))

afterEach(cleanup)

it('edits only the selected profile’s limits and keeps the draft when saving fails', async () => {
  const scope = { connectionId: 'remote', profile: 'work' }
  read.mockResolvedValue({ platforms: { sms: { enabled: false, extra: { other: true } } } })
  save.mockRejectedValueOnce(new Error('Save refused')).mockResolvedValue({ ok: true })
  render(<SmsLimits platform={{ id: 'sms', settings: ['send_limits'] }} scopeProfile={scope} />)
  fireEvent.click(screen.getByRole('button', { name: 'Sending limits' }))
  fireEvent.click(await screen.findByRole('switch', { name: 'Limit outgoing SMS' }))
  expect(read).toHaveBeenCalledWith(scope)
  const budget = screen.getByLabelText('Monthly budget')
  fireEvent.change(budget, { target: { value: '1' } })
  const submit = screen.getByRole('button', { name: 'Save' })
  expect((submit as HTMLButtonElement).disabled).toBe(true)
  fireEvent.change(budget, { target: { value: '22.35' } })
  expect(screen.getByText('$20.35')).toBeTruthy()
  fireEvent.click(submit)
  await screen.findByText('Save refused')
  expect((budget as HTMLInputElement).value).toBe('22.35')
  fireEvent.click(submit)
  await waitFor(() => expect(screen.queryByLabelText('Monthly budget')).toBeNull())
  expect(save).toHaveBeenLastCalledWith(
    {
      platforms: { sms: { extra: { send_limits: expect.objectContaining({ enabled: true, monthly_cents: 2235 }) } } }
    },
    scope
  )
})
