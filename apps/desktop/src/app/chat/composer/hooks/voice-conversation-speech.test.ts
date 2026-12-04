import { describe, expect, it, vi } from 'vitest'

import type { SpeechStreamSession } from '@/lib/voice-playback'

import { feedVoiceConversationSpeech } from './voice-conversation-speech'

function feeder(chunks: string[]) {
  const appended: string[] = []

  const session = {
    append: (text: string) => appended.push(text),
    finish: vi.fn(),
    flush: vi.fn()
  } as unknown as SpeechStreamSession

  const speechSession = { current: session }
  const active = { current: 'r1' as string | null }
  const spoken = { current: 0 }
  const busy = { current: false }
  let index = 0

  const feed = () => {
    const pending = index < chunks.length - 1
    const text = chunks[Math.min(index, chunks.length - 1)]
    index += 1
    feedVoiceConversationSpeech(speechSession, active, 'r1', () => ({ id: 'r1', pending, text }), spoken, busy)
  }

  return { appended, feed, session }
}

describe('feedVoiceConversationSpeech with a spoken block', () => {
  it('speaks only the block while the written reply keeps streaming', () => {
    const full = '<spoken>Listo, te lo dejé en pantalla.</spoken>\n\n- /home/x/archivo.ts\n\nPendiente tuyo: ninguno'
    const steps = [5, 12, 30, 47, 60, full.length].map(n => full.slice(0, n))
    const { appended, feed, session } = feeder(steps)

    steps.forEach(() => feed())

    expect(appended.join('')).toBe('Listo, te lo dejé en pantalla.')
    expect(session.finish).toHaveBeenCalled()
  })

  it('speaks a reply without the block whole, as before', () => {
    const full = 'Hola. Todo bien por aquí.'
    const { appended, feed } = feeder([full.slice(0, 6), full])

    feed()
    feed()

    expect(appended.join('')).toBe(full)
  })
})
