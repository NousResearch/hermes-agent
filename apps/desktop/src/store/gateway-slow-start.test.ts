import type { ConnectionState } from '@hermes/shared'
import { beforeEach, expect, it, vi } from 'vitest'

import { notifyResumeFailed } from '@/app/session/hooks/use-session-actions/resume-latches'
import type { HermesGateway } from '@/hermes'
import { notifyError } from '@/store/notifications'

import { shownSocketState } from './gateway-dial-failures'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

beforeEach(() => vi.mocked(notifyError).mockReset())

const closedWith = (reason: string) => ({ lastSocketClose: { code: 4513, reason } }) as HermesGateway

it.each<[string, ConnectionState]>([
  ['gateway_unavailable: gateway_starting:deadline', 'connecting'],
  ['gateway_unavailable: dial_timeout', 'connecting'],
  ['gateway_unavailable: gateway_absent:not_ready', 'closed'],
  ['', 'closed']
])('a dial the relay ended with "%s" shows as %s', (reason, shown) => {
  expect(shownSocketState(closedWith(reason), 'closed')).toBe(shown)
  expect(shownSocketState(closedWith(reason), 'open')).toBe('open')
})

it('reports a failed resume, but not one turned away while its machine is still being redialed', () => {
  notifyResumeFailed(
    new Error('Backend for "default" is reconnecting; retry after it settles.'),
    'Resume failed',
    's1',
    undefined
  )
  expect(notifyError).not.toHaveBeenCalled()

  notifyResumeFailed(new Error('session not found'), 'Resume failed', 's1', undefined)
  expect(notifyError).toHaveBeenCalledOnce()
})
