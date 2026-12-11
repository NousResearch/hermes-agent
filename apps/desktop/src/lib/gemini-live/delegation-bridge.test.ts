import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveTranscriptFragment } from '@/lib/voice-live'

import {
  DELEGATION_CONTEXT_CHARS,
  type DelegationBridgeIO,
  GeminiDelegationBridge,
  LATE_TRANSCRIPT_WAIT_MS,
  OUTCOME_SPEECH_GRACE_MS
} from './delegation-bridge'
import type { LiveTranscriptLine } from './transcript-pacer'

interface Delegation {
  callId: string
  context: LiveTranscriptFragment[]
  request: string
}

let lineIds = 0

/** Fresh id per call, like a new pacer line; pass `id` to model growth of an existing line. */
function fragment(speaker: 'assistant' | 'user', text: string, id = (lineIds += 1)): LiveTranscriptLine {
  return { endMs: 0, id, speaker, startMs: 0, text }
}

const plain = ({ endMs, speaker, startMs, text }: LiveTranscriptFragment): LiveTranscriptFragment => ({
  endMs,
  speaker,
  startMs,
  text
})

function harness() {
  const state = {
    canDeliver: true,
    generation: 1,
    ready: true,
    throwOnDelegation: false,
    transcripts: [] as LiveTranscriptLine[]
  }
  const sends: string[] = []
  const delegations: Delegation[] = []
  const timers = new Map<number, ReturnType<typeof setTimeout>>()
  let timerSeq = 0

  const io: DelegationBridgeIO = {
    canDeliver: () => state.canDeliver,
    clearTimer: id => clearTimeout(timers.get(id)),
    now: () => Date.now(),
    onDelegation: (callId, context, request) => {
      delegations.push({ callId, context, request })

      if (state.throwOnDelegation) {
        throw new Error('submit failed')
      }
    },
    sendControl: message => {
      if (!state.ready) {
        return false
      }

      sends.push(message)

      return true
    },
    setTimer: (fn, ms) => {
      timerSeq += 1
      timers.set(timerSeq, setTimeout(fn, ms))

      return timerSeq
    },
    socketGeneration: () => state.generation,
    transcripts: () => state.transcripts
  }

  return { bridge: new GeminiDelegationBridge(io), delegations, io, sends, state }
}

const delegate = (id: string, request = 'check the build') => ({
  args: { request },
  id,
  name: 'delegate_to_hermes'
})

interface WireMessage {
  clientContent: { turnComplete: boolean; turns: { parts: { text: string }[]; role: string }[] }
  toolResponse: { functionResponses: { id?: string; name: string; response: { status: string } }[] }
}

const parse = (message: string) => JSON.parse(message) as WireMessage

const ackStatus = (message: string) => parse(message).toolResponse.functionResponses[0]!.response.status

/** A call handed over and accepted, so its result may be delivered. */
const acceptedCall = (h: ReturnType<typeof harness>, wireId: string) => {
  h.bridge.onToolCall([delegate(wireId)])
  vi.advanceTimersByTime(250)

  const id = h.delegations.at(-1)!.callId

  h.bridge.accept(id, true)
  h.sends.length = 0

  return id
}

describe('GeminiDelegationBridge', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  describe('late transcript wait', () => {
    it('delays the delegation until the newest user fragment is stable for a poll', () => {
      const { bridge, delegations, state } = harness()

      state.transcripts = [fragment('user', 'check the')]
      bridge.onToolCall([delegate('c1')])

      vi.advanceTimersByTime(100)
      state.transcripts = [fragment('user', 'check the build')]
      vi.advanceTimersByTime(150)

      expect(delegations).toHaveLength(0)

      vi.advanceTimersByTime(249)

      expect(delegations).toHaveLength(0)

      vi.advanceTimersByTime(1)

      expect(delegations).toHaveLength(1)
      expect(delegations[0]).toMatchObject({ request: 'check the build' })
      expect(delegations[0]!.context.map(f => f.text)).toEqual(['check the build'])
    })

    it('stops waiting after the cap even when the transcript keeps changing', () => {
      const { bridge, delegations, state } = harness()

      state.transcripts = [fragment('user', 'a')]
      bridge.onToolCall([delegate('c1')])

      for (let step = 0; step < 4; step += 1) {
        state.transcripts = [fragment('user', `a${step}`)]
        vi.advanceTimersByTime(250)
      }

      state.transcripts = [fragment('user', 'still talking')]
      vi.advanceTimersByTime(LATE_TRANSCRIPT_WAIT_MS - 1000 - 1)

      expect(delegations).toHaveLength(0)

      vi.advanceTimersByTime(1)

      expect(delegations).toHaveLength(1)
      expect(delegations[0]!.context.map(f => f.text)).toEqual(['still talking'])
    })

    it('does not delegate a call withdrawn while it was still waiting', () => {
      const { bridge, delegations, sends } = harness()

      bridge.onToolCall([delegate('c1')])
      bridge.withdraw(['c1'])
      vi.advanceTimersByTime(5000)

      expect(delegations).toHaveLength(0)
      expect(sends).toHaveLength(0)
    })

    it('does not delegate calls pending when the socket is swapped', () => {
      const { bridge, delegations } = harness()

      bridge.onToolCall([delegate('c1')])
      bridge.withdrawAll()
      vi.advanceTimersByTime(5000)

      expect(delegations).toHaveLength(0)
    })
  })

  describe('delegation context', () => {
    it('is the newest whole unconsumed fragments within the char budget', () => {
      const { bridge, delegations, state } = harness()

      const oldest = fragment('user', 'a'.repeat(400))
      const middle = fragment('assistant', 'b'.repeat(400))
      const newest = fragment('user', 'c'.repeat(400))

      state.transcripts = [oldest, middle, newest]
      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)

      expect(delegations[0]!.context).toEqual([plain(middle), plain(newest)])
      expect(delegations[0]!.context.reduce((chars, f) => chars + f.text.length, 0)).toBeLessThanOrEqual(
        DELEGATION_CONTEXT_CHARS
      )
    })

    it('does not hand the same fragments to the next delegation', () => {
      const { bridge, delegations, state } = harness()

      state.transcripts = [fragment('user', 'first request')]
      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)

      state.transcripts = [...state.transcripts, fragment('user', 'second request')]
      bridge.onToolCall([delegate('c2')])
      vi.advanceTimersByTime(250)

      expect(delegations.map(d => d.context.map(f => f.text))).toEqual([['first request'], ['second request']])
    })
  })

  describe('accept', () => {
    it('sends exactly one running acknowledgement without scheduling', () => {
      const { bridge, delegations, sends, state } = harness()

      state.transcripts = [fragment('user', 'hello')]
      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)

      expect(sends).toHaveLength(0)

      bridge.accept(delegations[0]!.callId, true)
      bridge.accept(delegations[0]!.callId, true)

      expect(sends).toHaveLength(1)
      expect(ackStatus(sends[0]!)).toBe('running')
      expect(parse(sends[0]!).toolResponse.functionResponses[0]).toMatchObject({ id: 'c1', name: 'delegate_to_hermes' })
      expect(sends[0]).not.toContain('scheduling')
    })

    it('sends a failed acknowledgement and gives the consumed fragments back', () => {
      const { bridge, delegations, sends, state } = harness()

      state.transcripts = [fragment('user', 'do the thing')]
      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)
      bridge.accept(delegations[0]!.callId, false)

      expect(sends.map(ackStatus)).toEqual(['failed'])

      bridge.onToolCall([delegate('c2')])
      vi.advanceTimersByTime(250)

      expect(delegations[1]!.context.map(f => f.text)).toEqual(['do the thing'])
    })

    it('sends nothing for a withdrawn call, and a later result is still delivered', () => {
      const { bridge, delegations, sends } = harness()

      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)
      bridge.withdraw(['c1'])
      bridge.accept(delegations[0]!.callId, true)

      expect(sends).toHaveLength(0)

      bridge.deliver(delegations[0]!.callId, 'All green.')

      expect(sends).toHaveLength(1)
      expect(parse(sends[0]!).clientContent.turns[0]!.parts[0]!.text).toContain('All green.')
    })

    it('sends nothing when the socket generation changed since the call', () => {
      const { bridge, delegations, sends, state } = harness()

      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)
      state.generation += 1
      bridge.accept(delegations[0]!.callId, true)
      bridge.pump()

      expect(sends).toHaveLength(0)
    })

    it('retries an acknowledgement the socket refused on the next pump, once', () => {
      const { bridge, delegations, sends, state } = harness()

      bridge.onToolCall([delegate('c1')])
      vi.advanceTimersByTime(250)
      state.ready = false
      bridge.accept(delegations[0]!.callId, true)

      expect(sends).toHaveLength(0)

      state.ready = true
      bridge.pump()
      bridge.pump()

      expect(sends.map(ackStatus)).toEqual(['running'])
    })
  })

  describe('transcript cursor', () => {
    const fire = (h: ReturnType<typeof harness>, id: string) => {
      h.bridge.onToolCall([delegate(id)])
      vi.advanceTimersByTime(250)
    }

    it('keeps new context when old lines were evicted from the ring', () => {
      const h = harness()
      const old = Array.from({ length: 5 }, (_, i) => fragment('user', `old ${i}`))

      h.state.transcripts = old
      fire(h, 'c1')

      h.state.transcripts = [...old.slice(3), fragment('user', 'brand new')]
      fire(h, 'c2')

      expect(h.delegations[1]!.context.map(f => f.text)).toEqual(['brand new'])
    })

    it('picks up only the text appended to a still-open line after a delegation', () => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'open the', 7)]
      fire(h, 'c1')

      h.state.transcripts = [fragment('user', 'open the pod bay doors', 7)]
      fire(h, 'c2')

      expect(h.delegations.map(d => d.context.map(f => f.text))).toEqual([['open the'], [' pod bay doors']])
    })

    it('takes whole fragments only when the budget cannot hold the next one', () => {
      const h = harness()
      const older = fragment('user', 'x'.repeat(600))
      const newer = fragment('assistant', 'y'.repeat(600))

      h.state.transcripts = [older, newer]
      fire(h, 'c1')

      expect(h.delegations[0]!.context).toEqual([plain(newer)])
    })

    it('does not replay a line that did not fit into the next delegation', () => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'x'.repeat(600)), fragment('assistant', 'y'.repeat(600))]
      fire(h, 'c1')
      fire(h, 'c2')

      expect(h.delegations[1]!.context).toEqual([])
    })

    it('takes the word-aligned tail of a single fragment longer than the budget', () => {
      const h = harness()
      const words = Array.from({ length: 400 }, (_, i) => `w${i}`).join(' ')

      h.state.transcripts = [fragment('user', words)]
      fire(h, 'c1')

      const [only] = h.delegations[0]!.context

      expect(only!.text.length).toBeLessThanOrEqual(DELEGATION_CONTEXT_CHARS)
      expect(words.endsWith(only!.text)).toBe(true)
      expect(only!.text).toMatch(/^w\d+/)
      expect(words.charAt(words.length - only!.text.length - 1)).toBe(' ')
    })

    it.each(['refuses', 'throws'])('restores the exact offsets when the submit %s', kind => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'first words', 3)]
      fire(h, 'c1')
      h.bridge.accept(h.delegations[0]!.callId, true)

      h.state.transcripts = [fragment('user', 'first words and more', 3), fragment('assistant', 'reply', 4)]
      h.state.throwOnDelegation = kind === 'throws'
      fire(h, 'c2')
      h.state.throwOnDelegation = false

      if (kind === 'refuses') {
        h.bridge.accept(h.delegations[1]!.callId, false)
      }

      fire(h, 'c3')

      expect(h.delegations.at(-1)!.context.map(f => f.text)).toEqual([' and more', 'reply'])
    })

    it('keeps the first slice of an open line when an overlapping first delegation is refused', () => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'one', 1)]
      fire(h, 'c1')
      h.state.transcripts = [fragment('user', 'one two', 1)]
      fire(h, 'c2')
      h.bridge.accept(h.delegations[0]!.callId, false)
      h.bridge.accept(h.delegations[1]!.callId, true)
      h.state.transcripts = [fragment('user', 'one two three', 1)]
      fire(h, 'c3')

      // c2 owns " two"; the refused c1's "one" is available again, and nothing is handed out twice.
      expect(h.delegations.at(-1)!.context.map(f => f.text)).toEqual(['one', ' three'])
    })

    it('does not give a slice back when the overlapping delegation that took it is accepted', () => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'one', 1)]
      fire(h, 'c1')
      h.state.transcripts = [fragment('user', 'one two', 1)]
      fire(h, 'c2')
      h.bridge.accept(h.delegations[0]!.callId, true)
      h.bridge.accept(h.delegations[1]!.callId, false)
      h.state.transcripts = [fragment('user', 'one two three', 1)]
      fire(h, 'c3')

      expect(h.delegations.at(-1)!.context.map(f => f.text)).toEqual([' two three'])
    })
  })

  describe('per-call state', () => {
    const start = (h: ReturnType<typeof harness>, id: string) => {
      h.bridge.onToolCall([delegate(id)])
      vi.advanceTimersByTime(250)

      return h.delegations.at(-1)!.callId
    }

    it('gives a wire id reused on a later socket generation a new call', () => {
      const h = harness()

      start(h, 'same')
      h.bridge.withdrawAll()
      h.state.generation += 1
      start(h, 'same')

      expect(h.delegations).toHaveLength(2)
      expect(h.delegations[1]!.callId).not.toBe(h.delegations[0]!.callId)

      h.bridge.accept(h.delegations[1]!.callId, true)

      expect(h.sends.map(ackStatus)).toEqual(['running'])
    })

    it('ignores a duplicate wire id on the same generation', () => {
      const h = harness()

      start(h, 'dup')
      h.bridge.onToolCall([delegate('dup')])
      vi.advanceTimersByTime(5000)

      expect(h.delegations).toHaveLength(1)
    })

    it('never acks a call cancelled while onSubmit is pending, but still delivers its result once', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.bridge.withdraw(['c1'])
      h.bridge.accept(id, true)

      expect(h.sends).toHaveLength(0)

      h.bridge.deliver(id, 'Done.')
      h.bridge.deliver(id, 'Done again.')

      expect(h.sends).toHaveLength(1)
      expect(parse(h.sends[0]!).clientContent.turns[0]!.parts[0]!.text).toContain('Done.')
    })

    it('never acks a call whose socket was swapped while onSubmit is pending', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.bridge.withdrawAll()
      h.state.generation += 1
      h.bridge.accept(id, true)
      h.bridge.pump()

      expect(h.sends).toHaveLength(0)

      h.bridge.deliver(id, 'Late.')

      expect(h.sends).toHaveLength(1)
      expect(h.sends[0]).toContain('clientContent')
    })

    it('fails a call the owner skipped without ever promoting it to running', () => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'hello there', 1)]

      const id = start(h, 'c1')

      h.bridge.accept(id, false)
      h.bridge.accept(id, true)
      h.bridge.deliver(id, 'Late.')
      h.bridge.pump()

      expect(h.sends.map(ackStatus)).toEqual(['failed'])
      expect(h.bridge.activeCallId).toBeNull()

      h.bridge.onToolCall([delegate('c2')])
      vi.advanceTimersByTime(250)

      expect(h.delegations.at(-1)!.context.map(f => f.text)).toEqual(['hello there'])
    })

    it('sends nothing for a skipped call whose wire id was withdrawn', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.bridge.withdraw(['c1'])
      h.bridge.accept(id, false)
      h.bridge.pump()

      expect(h.sends).toHaveLength(0)
    })

    it('never submits a call whose socket changed before the late-transcript wait ended', () => {
      const h = harness()

      h.bridge.onToolCall([delegate('c1')])
      h.state.generation += 1
      vi.advanceTimersByTime(LATE_TRANSCRIPT_WAIT_MS)

      expect(h.delegations).toHaveLength(0)
      expect(h.sends).toHaveLength(0)
    })

    it('sends the ack before a result that arrived while the ack was still refused', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.state.ready = false
      h.bridge.accept(id, true)
      h.bridge.deliver(id, 'Early result')

      expect(h.sends).toHaveLength(0)

      h.state.ready = true
      h.bridge.pump()

      expect(h.sends.map(message => ('toolResponse' in parse(message) ? 'ack' : 'result'))).toEqual(['ack', 'result'])
    })

    it('ignores a result for a call the owner has not accepted and never acks it running', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.bridge.deliver(id, 'Fast')
      h.bridge.pump()

      expect(h.sends).toHaveLength(0)

      h.bridge.accept(id, false)
      h.bridge.deliver(id, 'Later')

      expect(h.sends.map(ackStatus)).toEqual(['failed'])
    })

    it('re-reads the context when the serialized submit starts', () => {
      const h = harness()

      h.state.transcripts = [fragment('user', 'first words', 1)]

      const id = start(h, 'c1')

      expect(h.delegations[0]!.context.map(f => f.text)).toEqual(['first words'])

      h.state.transcripts = [fragment('user', 'first words more words', 1)]

      expect(h.bridge.beginSubmit(id).map(f => f.text)).toEqual(['first words more words'])

      h.bridge.accept(id, true)

      expect(h.bridge.beginSubmit(id)).toEqual([])
    })

    it('survives an ack send that throws once and sends the result as a text turn', () => {
      const h = harness()
      const id = start(h, 'c1')
      const send = h.io.sendControl
      let thrown = false

      h.io.sendControl = message => {
        if (!thrown) {
          thrown = true

          throw new Error('socket send failed')
        }

        return send(message)
      }

      expect(() => h.bridge.accept(id, true)).not.toThrow()

      h.bridge.deliver(id, 'Done.')
      h.bridge.pump()

      expect(h.sends.map(message => ('toolResponse' in parse(message) ? 'ack' : 'result'))).toEqual(['ack', 'result'])
    })

    it('does not throw out of skip when the failed ack send throws', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.io.sendControl = () => {
        throw new Error('socket send failed')
      }

      expect(() => h.bridge.accept(id, false)).not.toThrow()
    })

    it('does not deliver a result for a refused call', () => {
      const h = harness()
      const id = start(h, 'c1')

      h.bridge.accept(id, false)
      h.bridge.deliver(id, 'ghost')

      expect(h.sends.map(ackStatus)).toEqual(['failed'])
    })
  })

  describe('unknown function', () => {
    it('is failed immediately and never reaches the delegation handler', () => {
      const { bridge, delegations, sends } = harness()

      bridge.onToolCall([{ args: {}, id: 'x1', name: 'open_pod_bay_doors' }])

      expect(sends.map(ackStatus)).toEqual(['failed'])
      expect(parse(sends[0]!).toolResponse.functionResponses[0]).toMatchObject({ id: 'x1', name: 'open_pod_bay_doors' })

      vi.advanceTimersByTime(5000)

      expect(delegations).toHaveLength(0)
      expect(sends).toHaveLength(1)
    })
  })

  describe('deliver', () => {
    it('queues until the model is idle, then sends one fenced text turn', () => {
      const h = harness()
      const { bridge, sends, state } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      state.canDeliver = false
      bridge.deliver(ids['c1'], 'The build passed.')
      bridge.pump()

      expect(sends).toHaveLength(0)

      state.canDeliver = true
      bridge.pump()
      bridge.pump()

      expect(sends).toHaveLength(1)

      const message = parse(sends[0]!).clientContent

      expect(message.turnComplete).toBe(true)
      expect(message.turns[0]!.role).toBe('user')
      expect(message.turns[0]!.parts[0]!.text).toContain('<hermes_result>')
      expect(message.turns[0]!.parts[0]!.text).toContain('The build passed.')
    })

    it('sends one result per id however often it is delivered', () => {
      const h = harness()
      const { bridge, sends } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      bridge.deliver(ids['c1'], 'first')
      bridge.deliver(ids['c1'], 'second')
      bridge.noteModelOutput()
      bridge.deliver(ids['c1'], 'third')
      bridge.pump()

      expect(sends).toHaveLength(1)
      expect(sends[0]).toContain('first')
    })

    it('holds the next queued result until the model has voiced the previous one', () => {
      const h = harness()
      const { bridge, sends } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      bridge.deliver(ids['c1'], 'one')
      bridge.deliver(ids['c2'], 'two')
      bridge.pump()

      expect(sends).toHaveLength(1)

      bridge.noteModelOutput()
      bridge.pump()

      expect(sends).toHaveLength(2)
      expect(sends[1]).toContain('two')
    })

    it('keeps the result queued while the socket is not ready', () => {
      const h = harness()
      const { bridge, sends, state } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      state.ready = false
      bridge.deliver(ids['c1'], 'later')

      expect(sends).toHaveLength(0)

      state.ready = true
      bridge.pump()

      expect(sends).toHaveLength(1)
    })
  })

  describe('outcome speech grace', () => {
    it('resends the result exactly once when the model stays silent', () => {
      const h = harness()
      const { bridge, sends } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      bridge.deliver(ids['c1'], 'Quiet result')
      vi.advanceTimersByTime(OUTCOME_SPEECH_GRACE_MS - 1)

      expect(sends).toHaveLength(1)

      vi.advanceTimersByTime(1)

      expect(sends).toHaveLength(2)
      expect(sends[1]).toBe(sends[0])

      vi.advanceTimersByTime(10 * OUTCOME_SPEECH_GRACE_MS)

      expect(sends).toHaveLength(2)
    })

    it('does not resend once the model produced output', () => {
      const h = harness()
      const { bridge, sends } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      bridge.deliver(ids['c1'], 'Spoken result')
      vi.advanceTimersByTime(2000)
      bridge.noteModelOutput()
      vi.advanceTimersByTime(10 * OUTCOME_SPEECH_GRACE_MS)

      expect(sends).toHaveLength(1)
    })

    it('waits for idle before resending', () => {
      const h = harness()
      const { bridge, sends, state } = h
      const ids = { c1: acceptedCall(h, 'c1'), c2: acceptedCall(h, 'c2') }

      bridge.deliver(ids['c1'], 'Busy result')
      state.canDeliver = false
      vi.advanceTimersByTime(OUTCOME_SPEECH_GRACE_MS)

      expect(sends).toHaveLength(1)

      state.canDeliver = true
      bridge.pump()

      expect(sends).toHaveLength(2)
    })
  })

  describe('dispose', () => {
    it('stops pending polls, resends and deliveries', () => {
      const h = harness()
      const { bridge, delegations, sends } = h
      const early = acceptedCall(h, 'c0')
      const late = acceptedCall(h, 'c2')

      delegations.length = 0
      bridge.onToolCall([delegate('c1')])
      bridge.deliver(early, 'result')
      bridge.dispose()
      bridge.deliver(late, 'late')
      vi.advanceTimersByTime(10 * OUTCOME_SPEECH_GRACE_MS)

      expect(delegations).toHaveLength(0)
      expect(sends).toHaveLength(1)
    })
  })
})
