import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import {
  answerGroupRequests,
  CANONICAL_GROUP_CAPABILITIES,
  localGatewaySdkMock
} from './canonical-group-contract-test-utils'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'
import { translateBotsIn } from './i18n-test-helper'

const { paneNeedsUser, request } = vi.hoisted(() => ({ paneNeedsUser: vi.fn(), request: vi.fn() }))
vi.mock('@hermes/plugin-sdk', async importOriginal =>
  localGatewaySdkMock(await importOriginal<typeof HermesSdk>(), request, () => translateBotsIn('en'), { paneNeedsUser })
)
afterEach(() => {
  cleanup()
  request.mockReset()
  localStorage.clear()
})

it('signals each new approval of a gateway-owned room once, and no retry card', async () => {
  const room = {
    room_id: 'covered',
    name: 'Covered',
    members: [{ member_id: 'a', profile: 'a', handle: 'a', display_name: 'Ada' }]
  }
  const action = (kind: string, request_id?: string) => ({
    kind,
    task_id: 't',
    member_id: 'a',
    execution_generation: 1,
    request_id
  })
  let pending = [action('retry')]

  answerGroupRequests(request, {
    local: method =>
      (
        {
          'groups.capabilities': CANONICAL_GROUP_CAPABILITIES,
          'groups.log': { events: [], has_more: false },
          'groups.state': {
            room,
            driver_status: { running: true, working: false, pending_actions: pending.map(item => ({ ...item })) }
          }
        } as Record<string, unknown>
      )[method]
  })
  render(
    <CanonicalGroupWorkspace
      binding={{ connectionId: 'local', profile: 'default', roomId: room.room_id }}
      paneId="room-pane"
    />
  )
  const retry = await screen.findByRole('button', { name: 'Retry' })
  expect(paneNeedsUser).not.toHaveBeenCalled()

  // Retry reads the room again: it now waits for an approval, whose card offers Refresh.
  pending = [action('approval', 'r-1')]
  await act(async () => {
    fireEvent.click(retry)
  })
  const refresh = await screen.findByRole('button', { name: 'Refresh' })
  // The signal follows the card a moment later.
  await vi.waitFor(() => expect(paneNeedsUser.mock.calls).toEqual([['room-pane']]))

  await act(async () => {
    fireEvent.click(refresh)
  })
  expect(paneNeedsUser).toHaveBeenCalledTimes(1)

  pending = [action('approval', 'r-2')]
  await act(async () => {
    fireEvent.click(refresh)
  })
  await vi.waitFor(() => expect(paneNeedsUser).toHaveBeenCalledTimes(2))
})
