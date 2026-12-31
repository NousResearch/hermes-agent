// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ResponseTurns, type TurnKind } from './realtime-socket-turns'

describe('ResponseTurns', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("a progress line still waiting when Hermes' answer arrives is never said after it", () => {
    const io = { create: vi.fn(), say: vi.fn() }
    const turns = new ResponseTurns(io)

    turns.requestResponse()
    turns.responseCreated('ack')
    // A progress line is asked for while the acknowledgement plays: it waits for the slot.
    turns.requestResponse()
    // Hermes finished: its answer is handed over before the slot frees.
    turns.speak('Lisbon will be warmest this weekend.', true)
    turns.responseDone('ack')
    expect(io.say).toHaveBeenCalledWith('Lisbon will be warmest this weekend.')
    turns.responseCreated('say')
    turns.responseDone('say')
    vi.advanceTimersByTime(5_000)

    // Only the acknowledgement ever asked the model for a turn of its own.
    expect(io.create).toHaveBeenCalledTimes(1)
  })

  it('sentences of a replaced request still waiting for the slot are never said', () => {
    const io = { create: vi.fn(), say: vi.fn() }
    const turns = new ResponseTurns(io)

    turns.requestResponse()
    turns.responseCreated('steer-ack')
    turns.speak('Lisbon will be warmest, Paris is at 8 degrees.', true)
    turns.dropRelayed()
    turns.responseDone('steer-ack')
    vi.advanceTimersByTime(5_000)
    expect(io.say).not.toHaveBeenCalled()

    turns.speak('Lisbon will be warmest, Rome is at 16 degrees.', true)
    expect(io.say).toHaveBeenCalledWith('Lisbon will be warmest, Rome is at 16 degrees.')
  })

  it("a replaced long answer's close waiting for the slot never asks the voice to sum it up", () => {
    const io = { create: vi.fn(), say: vi.fn() }
    const turns = new ResponseTurns(io)

    turns.speak('First of three Paris picks.', true)
    turns.responseCreated('say1')
    turns.requestResponse('close')
    turns.dropRelayed()
    turns.responseDone('say1')
    vi.advanceTimersByTime(5_000)

    expect(io.create).not.toHaveBeenCalled()
  })

  it("a long answer's close waiting behind the answer's last sentence still runs", () => {
    const io = { create: vi.fn(), say: vi.fn() }
    const turns = new ResponseTurns(io)

    turns.speak('First of three picks.', true)
    turns.responseCreated('say1')
    // The close restates Hermes' answer: it is not a stale progress line.
    turns.requestResponse('close')
    turns.speak('Second of three picks.', true)
    turns.responseDone('say1')
    turns.responseCreated('say2')
    turns.responseDone('say2')

    expect(io.create).toHaveBeenCalledTimes(1)
  })

  it.each<[TurnKind, TurnKind]>([
    ['close', 'nudge'],
    ['nudge', 'close']
  ])(
    'two turns waiting for the slot (%s, then %s) both run, each instruction right before its own response',
    (first, second) => {
      const log: string[] = []
      const io = { create: () => log.push('create'), say: vi.fn() }
      const turns = new ResponseTurns(io)

      turns.speak('Last sentence of the answer.', true)
      turns.responseCreated('say')
      turns.requestResponse(first, () => log.push(`note:${first}`))
      turns.requestResponse(second, () => log.push(`note:${second}`))
      // Nothing is sent while the slot is busy.
      expect(log).toEqual([])

      turns.responseDone('say')
      turns.responseCreated('r1')
      turns.responseDone('r1')
      turns.responseCreated('r2')
      turns.responseDone('r2')

      expect(log).toEqual([`note:${first}`, 'create', `note:${second}`, 'create'])
    }
  )

  it('repeated "respond now" presses while the slot is busy start one reply, keeping its place before a close', () => {
    const log: string[] = []
    const io = { create: () => log.push('create'), say: vi.fn() }
    const turns = new ResponseTurns(io)

    turns.speak('Last sentence of the answer.', true)
    turns.responseCreated('say')
    turns.requestResponse('nudge', () => log.push('note:nudge'))
    turns.requestResponse('close', () => log.push('note:close'))
    turns.requestResponse('nudge', () => log.push('note:nudge'))
    turns.requestResponse('nudge', () => log.push('note:nudge'))

    turns.responseDone('say')
    turns.responseCreated('r1')
    turns.responseDone('r1')
    turns.responseCreated('r2')
    turns.responseDone('r2')

    expect(log).toEqual(['note:nudge', 'create', 'note:close', 'create'])
  })
})
