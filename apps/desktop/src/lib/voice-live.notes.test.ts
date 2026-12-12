// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'
import { voiceProgressNote } from './voice-progress'

// GPT-Live speaks (paraphrases) every `session.commentary.append`; `session.thinking.append` is
// context it may use later without saying it. A Hermes status note must only ever travel as
// thinking, worded as a labelled record, and the result's commentary must be the reply alone.

const handlers: VoiceLiveHandlers = {
  onClosed: () => undefined,
  onDelegation: () => undefined,
  onError: () => undefined
}

async function connected() {
  const sent: Record<string, unknown>[] = []

  const channel = {
    addEventListener: () => undefined,
    readyState: 'open' as const,
    send: (raw: string) => sent.push(JSON.parse(raw))
  }

  const PeerConnection = class {
    addEventListener = () => undefined
    connectionState = 'new'
    createDataChannel = () => channel
    createOffer = async () => ({})
    iceGatheringState = 'complete'
    localDescription = { sdp: 'v=0\r\n' }
    setLocalDescription = async () => undefined
    setRemoteDescription = async () => undefined
  }

  Object.defineProperty(globalThis, 'RTCPeerConnection', { configurable: true, value: PeerConnection })
  Object.defineProperty(window.navigator, 'mediaDevices', {
    configurable: true,
    value: { getUserMedia: async () => ({ getAudioTracks: () => [] }) }
  })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      api: vi.fn(async () => ({ ok: true, session: { id: 's1' }, transport: { sdp: 'answer', type: 'answer' } }))
    }
  })

  const session = new VoiceLiveSession(handlers)
  await session.start([])

  return { sent, session }
}

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  Reflect.deleteProperty(globalThis, 'RTCPeerConnection')
  Reflect.deleteProperty(window.navigator, 'mediaDevices')
})

const NOTE = voiceProgressNote({
  stepsDone: 4,
  tool: { args: { query: 'reservable restaurants downtown Austin' }, name: 'web_search' }
})

const REPLY = 'Here are three solid downtown options: La Condesa, Roaring Fork and Perry’s Steakhouse.'

describe('GPT-Live status notes', () => {
  it('a progress note goes out as a silent thinking item worded as a status record, never as speech', async () => {
    const { sent, session } = await connected()

    session.think('d1', NOTE!)
    session.progress('d1', NOTE)

    expect(sent[0]).toEqual({
      content:
        'Status (do not read out): the task is still running, nothing is finished; latest: searching the web for ' +
        '"reservable restaurants downtown Austin"; 4 steps taken so far.',
      delegation_id: 'd1',
      event_id: 'think_1',
      type: 'session.thinking.append'
    })
    expect(sent[1]).toMatchObject({ delegation_id: 'd1', type: 'session.thinking.append' })
    expect(sent.filter(frame => frame.type === 'session.commentary.append')).toEqual([])
  })

  it("the result's spoken frame carries only the reply text, whatever notes went before it", async () => {
    const { sent, session } = await connected()

    session.think('d1', NOTE!)
    session.progress('d1', NOTE)
    session.speak('d1', REPLY)

    expect(sent.filter(frame => frame.type === 'session.commentary.append')).toEqual([
      { content: REPLY, delegation_id: 'd1', event_id: 'say_3', type: 'session.commentary.append' }
    ])
  })
})
