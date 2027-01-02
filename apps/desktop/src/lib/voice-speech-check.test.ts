// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { clearVoiceClientConfigCache, transcribeAudioClientDirect } from './voice-client-direct'

const INVENTED = 'Subtitles by the example community'
const take = new Blob(['room noise'], { type: 'audio/webm' })

/** The agent's machine: hands out a provider the app calls itself, and answers the speech check with `check`. */
function machine(check: () => Promise<unknown>) {
  const asked: string[] = []

  const api = vi.fn(async ({ path }: { path: string }) => {
    asked.push(path)

    return path === '/api/audio/voice-config'
      ? {
          ok: true,
          stt: {
            mode: 'direct',
            wire: 'openai-multipart',
            provider: 'groq',
            base_url: 'https://api.groq.com/openai/v1',
            api_key: 'gsk_test',
            model: null,
            language: null
          },
          tts: { mode: 'relay' }
        }
      : check()
  })

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })

  return asked
}

beforeEach(() => {
  clearVoiceClientConfigCache()
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(JSON.stringify({ text: INVENTED })))
  )
})

afterEach(() => {
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.unstubAllGlobals()
})

it('a hands-free take in which nobody spoke comes back empty, whatever the provider wrote for it', async () => {
  machine(async () => ({ ok: true, speech: false }))
  await expect(transcribeAudioClientDirect(take, undefined, true)).resolves.toBe('')
})

it.each([
  ['speech was heard', async () => ({ ok: true, speech: true })],
  ['the machine cannot tell', async () => ({ ok: true, speech: null })],
  ['an older machine has no check', async () => Promise.reject(new Error('404'))],
  ['the check never answers', () => new Promise(() => {})]
])('the words go through when %s', async (_case, check) => {
  machine(check)
  await expect(transcribeAudioClientDirect(take, undefined, true)).resolves.toBe(INVENTED)
})

it('dictation is never checked', async () => {
  const asked = machine(async () => ({ ok: true, speech: false }))
  await expect(transcribeAudioClientDirect(take)).resolves.toBe(INVENTED)
  expect(asked).toEqual(['/api/audio/voice-config'])
})
