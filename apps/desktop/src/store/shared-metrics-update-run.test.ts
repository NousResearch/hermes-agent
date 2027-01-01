// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, expect, it, vi } from 'vitest'

import { reportPendingUpdateRun } from './shared-metrics'

const run = {
  outcome: 'failed',
  mechanism: 'microsoft-store',
  duration_ms: 1,
  failed_stage: 'apply',
  failure_class: 'canceled'
}

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
})

function pending() {
  const ack = vi.fn(async (_sent: boolean): Promise<void> => {})
  Object.assign(window, { hermesDesktop: { updates: { takePendingRun: async () => run, ackPendingRun: ack } } })

  return ack
}

it('counts the run without its class on a gateway that refuses the new field', async () => {
  const ack = pending()
  const sent: string[] = []

  await reportPendingUpdateRun(async <T>(_method: string, params?: Record<string, unknown>): Promise<T> => {
    const wire = JSON.stringify(params)
    sent.push(wire)

    if (wire.includes('failure_class')) {
      throw new JsonRpcGatewayError('Extra inputs are not permitted', { code: 4000 })
    }

    return { ok: true } as T
  })

  const { failure_class: _dropped, ...legacy } = run
  expect(sent.map(wire => JSON.parse(wire))).toEqual([run, legacy])
  expect(ack).toHaveBeenCalledWith(true)
})

it('keeps the record, unsent, after any other error', async () => {
  const ack = pending()
  const request = vi.fn().mockRejectedValue(new Error('socket closed'))

  await reportPendingUpdateRun(request)
  expect(request).toHaveBeenCalledTimes(1)
  expect(ack).toHaveBeenCalledWith(false)
})
