import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type * as Gateway from '@/store/gateway'
import { requestGatewayForAgent, requestGatewayForProfile } from '@/store/gateway'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import { forgetSessionOwnerHintsForSession, setSessionOwnerHint } from '@/store/session'

import { SessionActionsMenu } from './session-actions-menu'

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof Gateway>()),
  requestGatewayForAgent: vi.fn(),
  requestGatewayForProfile: vi.fn()
}))

const rpc = vi.mocked(requestGatewayForAgent)
const owner = { connectionId: 'east', profile: 'research' }
const ready = {
  status: 'ready',
  session_id: 's',
  provider: 'vendor',
  model: 'm1',
  coverage: 'a'.repeat(64),
  message_count: 4,
  last_row_id: 7
}
const generated = { ...ready, status: 'generated', summary: { decisions: ['A'], completed: ['B'], outstanding: ['C'] } }

afterEach(() => {
  cleanup()
  rpc.mockReset()
  vi.mocked(requestGatewayForProfile).mockReset()
  forgetSessionOwnerHintsForSession('s')
  $gatewayActivationEpoch.set($gatewayActivationEpoch.get() + 1)
})

function menu(route = owner) {
  return (
    <SessionActionsMenu ownerRoute={route} sessionId="s" title="Plans">
      <button type="button">Actions</button>
    </SessionActionsMenu>
  )
}

async function open() {
  const trigger = screen.getByText('Actions')
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
  fireEvent.click(trigger)
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Chat summary' }))
}

it('previews only on demand, confirms exact coverage, retains edits across reopen and fails closed on change', async () => {
  rpc.mockResolvedValueOnce(ready).mockResolvedValueOnce(generated)
  render(menu())
  expect(rpc).not.toHaveBeenCalled()
  await open()
  const generate = await screen.findByText('Generate')
  expect(screen.getByText(/vendor/)).toBeTruthy()
  expect(screen.getByText(/m1/)).toBeTruthy()
  expect(screen.getByText(/4 messages/)).toBeTruthy()
  expect(screen.getByText(/charges may apply/i)).toBeTruthy()
  expect(rpc).toHaveBeenCalledTimes(1)
  expect(rpc.mock.calls[0]?.slice(2, 4)).toEqual([
    'session.summary',
    { action: 'preview', session_id: 's', profile: 'research' }
  ])
  fireEvent.click(generate)
  expect(await screen.findByDisplayValue('A')).toBe(screen.getByLabelText('Decisions'))
  expect(screen.getByDisplayValue('B')).toBe(screen.getByLabelText('Completed'))
  expect(screen.getByDisplayValue('C')).toBe(screen.getByLabelText('Outstanding'))
  expect(rpc.mock.calls[1]?.slice(0, 2)).toEqual(['east', 'research'])
  expect(rpc.mock.calls[1]?.[3]).toEqual({
    session_id: 's',
    profile: 'research',
    action: 'generate',
    coverage: ready.coverage
  })
  fireEvent.change(screen.getByLabelText('Decisions'), { target: { value: 'edited' } })
  fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
  const next = { ...ready, message_count: 6, last_row_id: 10, coverage: 'b'.repeat(64) }
  rpc.mockResolvedValueOnce(next).mockResolvedValueOnce({ session_id: 's', status: 'changed' })
  await open()
  expect(await screen.findByText(/2 new messages/)).toBeTruthy()
  fireEvent.click(screen.getByText('Update'))
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(screen.getByDisplayValue('edited')).toBeTruthy()
  expect(screen.queryByText('Update')).toBeNull()
  expect(rpc.mock.calls[3]?.[3]).toEqual({
    session_id: 's',
    profile: 'research',
    action: 'generate',
    coverage: next.coverage
  })
  expect(rpc).toHaveBeenCalledTimes(4)
})

it.each([
  { status: 'restricted' },
  { status: 'unsupported' },
  { status: 'failed' },
  { ...ready, coverage: '' },
  { ...ready, session_id: 'other' }
])('does not offer generation for an unsafe preview: %o', async result => {
  rpc.mockResolvedValueOnce({ session_id: 's', ...result })
  render(menu())
  await open()
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(screen.queryByText('Generate')).toBeNull()
  expect(rpc).toHaveBeenCalledTimes(1)
})

it('drops a late generation after changing connection and never displays a raw RPC error', async () => {
  const pending = Promise.withResolvers<typeof generated>()
  rpc
    .mockResolvedValueOnce(ready)
    .mockReturnValueOnce(pending.promise)
    .mockRejectedValueOnce(new Error('private transcript'))
  const view = render(menu())
  await open()
  fireEvent.click(await screen.findByText('Generate'))
  view.rerender(menu({ ...owner, connectionId: 'west' }))
  await act(async () => pending.resolve(generated))
  expect(screen.queryByRole('dialog')).toBeNull()
  await open()
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(screen.queryByText(/private transcript/)).toBeNull()
  expect(screen.queryByRole('textbox')).toBeNull()
})
it('uses the tab owner, not the ambient connection, and dismisses on gateway reactivation', async () => {
  setSessionOwnerHint('s', owner)
  rpc.mockResolvedValueOnce(ready)
  render(
    <SessionActionsMenu sessionId="s" surface="tab" title="Plans">
      <button type="button">Actions</button>
    </SessionActionsMenu>
  )
  await open()
  await screen.findByText('Generate')
  expect(rpc.mock.calls[0]?.slice(0, 2)).toEqual(['east', 'research'])
  act(() => $gatewayActivationEpoch.set($gatewayActivationEpoch.get() + 1))
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(rpc).toHaveBeenCalledTimes(1)
})

it('rejects a generated response outside the reviewed coverage and requires a fresh preview', async () => {
  rpc
    .mockResolvedValueOnce(ready)
    .mockResolvedValueOnce({ ...generated, coverage: 'c'.repeat(64) })
    .mockResolvedValueOnce(ready)
  render(menu())
  await open()
  fireEvent.click(await screen.findByText('Generate'))
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(screen.queryByRole('textbox')).toBeNull()
  fireEvent.click(screen.getByText('Preview again'))
  expect(await screen.findByText('Generate')).toBeTruthy()
  expect(rpc.mock.calls[2]?.[3]).toEqual({ session_id: 's', profile: 'research', action: 'preview' })
})
it('pins both requests to the exact socket and backend target with time for the provider queue', async () => {
  const route = { ...owner, targetProfile: 'backend' }
  setSessionOwnerHint('s', { ...owner, connectionId: 'west' })
  rpc.mockResolvedValueOnce(ready).mockResolvedValueOnce(generated)
  render(menu(route))
  await open()
  fireEvent.click(await screen.findByText('Generate'))
  await screen.findByDisplayValue('A')
  expect(rpc.mock.calls).toEqual(
    ['preview', 'generate'].map(action => [
      'east',
      'research',
      'session.summary',
      { action, session_id: 's', profile: 'backend', ...(action === 'generate' ? { coverage: ready.coverage } : {}) },
      90000,
      expect.any(AbortSignal)
    ])
  )
  expect(requestGatewayForProfile).not.toHaveBeenCalled()
})

it('does not guess a connection from an unbound profile', async () => {
  render(
    <SessionActionsMenu profile="research" sessionId="s" title="Plans">
      <button type="button">Actions</button>
    </SessionActionsMenu>
  )
  await open()
  await screen.findByRole('alert')
  expect(requestGatewayForProfile).not.toHaveBeenCalled()
  expect(rpc).not.toHaveBeenCalled()
})

it.each(['ready', 'unsupported', 'cold'])('discloses text-only and warm session requirements for %s', async status => {
  if (status === 'cold') {
    rpc.mockRejectedValueOnce({ data: { reason: 'not_found' } })
  } else {
    rpc.mockResolvedValueOnce({ ...ready, status })
  }
  render(menu())
  await open()
  if (status === 'ready') {
    await screen.findByText('Generate')
  } else {
    await screen.findByRole('alert')
    expect(screen.queryByText('Generate')).toBeNull()
  }
  expect(screen.getByText(/after a restart or model change/i)).toBeTruthy()
  expect(screen.getByText(/chats with attachments are not supported/i)).toBeTruthy()
  expect(rpc).toHaveBeenCalledTimes(1)
})
