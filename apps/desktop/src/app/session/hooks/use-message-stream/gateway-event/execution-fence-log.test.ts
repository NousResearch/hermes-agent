// #161907 C3: a frame the execution fence drops leaves no other trace. One
// debug line per rejected frame, with the generations that decided it, is what
// tells a lost `message.complete` apart from one the backend never sent.
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { renderMessageStream } from '../test-harness'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

it('logs each rejected execution frame once with its reason, and nothing for an admitted one', () => {
  const debug = vi.spyOn(console, 'debug').mockImplementation(() => undefined)
  const stream = renderMessageStream('fence-log')

  const send = (event: Record<string, unknown>) =>
    act(() => stream.handleEvent({ session_id: 'fence-log', ...event } as never))

  const dropped = () => debug.mock.calls.filter(([tag]) => tag === '[execution-fence] dropped')

  // The turn's own start is admitted: the log must stay silent.
  send({ type: 'message.start', authority_epoch: 2, execution_generation: 4 })
  expect(dropped()).toHaveLength(0)

  // A newer owner takes over, retiring epoch 2.
  send({ type: 'session.info', authority_epoch: 3, execution_generation: 1, payload: { running: true } })

  // The retired owner's late terminal frame is dropped.
  send({
    admission_id: 'admission-4',
    authority_epoch: 2,
    execution_generation: 4,
    payload: { text: 'late reply' },
    type: 'message.complete'
  })

  expect(dropped()).toHaveLength(1)
  expect(dropped()[0]?.[1]).toMatchObject({
    admissionId: 'admission-4',
    authorityEpoch: '3',
    authorityGeneration: 1,
    authorityTerminal: false,
    eventType: 'message.complete',
    frameEpoch: '2',
    frameGeneration: 4,
    reason: 'retired_epoch',
    sessionId: 'fence-log'
  })
})
