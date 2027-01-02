// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'

import {
  clearVoiceClientConfigCache,
  type DirectTtsConfig,
  directTtsConfig,
  fetchVoiceClientConfig,
  isSttSilenceHallucination,
  streamSpeechClientDirect,
  synthesizeSpeechClientDirect,
  transcribeAudioClientDirect,
  transcriptFromOpenAiMultipartBody
} from './voice-client-direct'

const directStt = {
  mode: 'direct',
  wire: 'openai-multipart',
  provider: 'groq',
  base_url: 'https://api.groq.com/openai/v1',
  api_key: 'gsk_test',
  model: 'whisper-large-v3-turbo',
  language: 'en'
} as const

const relay = { mode: 'relay', reason: 'local provider' } as const

function mockDesktopApi(response: unknown) {
  const api = vi.fn(async (_request: unknown) => response)

  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api }
  })

  return api
}

describe('fetchVoiceClientConfig', () => {
  beforeEach(() => clearVoiceClientConfigCache())

  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
  })

  it('fetches from /api/audio/voice-config with the ambient scope and caches per scope', async () => {
    const api = mockDesktopApi({ ok: true, stt: directStt, tts: relay })
    setApiRequestConnection('gw-remote')
    setApiRequestProfile('research')

    const first = await fetchVoiceClientConfig()
    const second = await fetchVoiceClientConfig()

    expect(first?.stt).toEqual(directStt)
    expect(second).toBe(first)
    // One fetch — the second call served from the scope cache.
    expect(api).toHaveBeenCalledTimes(1)

    const request = api.mock.calls[0][0] as { connectionId?: string; path: string; profile?: string }
    expect(request.path).toBe('/api/audio/voice-config')
    expect(request.profile).toBe('research')
    // hermesApi carries the ambient registry connection tag — the config
    // must come from the backend the user is talking to.
    expect(request.connectionId).toBe('gw-remote')
  })

  it("a scope switch never reuses another scope's credentials", async () => {
    const api = mockDesktopApi({ ok: true, stt: directStt, tts: relay })
    setApiRequestProfile('alpha')
    await fetchVoiceClientConfig()

    setApiRequestProfile('beta')
    await fetchVoiceClientConfig()

    expect(api).toHaveBeenCalledTimes(2)
  })

  it('resolves null on an older backend without the endpoint', async () => {
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { api: vi.fn(async () => Promise.reject(new Error('404'))) }
    })

    expect(await fetchVoiceClientConfig()).toBeNull()
  })
})

describe('transcribeAudioClientDirect', () => {
  beforeEach(() => clearVoiceClientConfigCache())

  afterEach(() => {
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  const dictated = '{"text":"draft","status":"approved"}'

  it.each([
    dictated,
    JSON.stringify({ text: dictated }),
    JSON.stringify({ text: JSON.stringify({ text: dictated, usage: null, languages: [] }), extra_fields: {} })
  ])('preserves dictated JSON in %s', async body => {
    mockDesktopApi({ ok: true, stt: directStt, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(body))
    )

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe(dictated)
  })

  it.each([
    ['JSON response with null error', JSON.stringify({ text: 'hello', error: null }), 'application/json', 'hello'],
    [
      'JSON response with unfamiliar metadata',
      JSON.stringify({ text: 'hello', request_id: 'req_123', provider_meta: { ms: 42 } }),
      'application/json; charset=utf-8',
      'hello'
    ],
    ['JSON silence with null error', JSON.stringify({ text: '', error: null }), 'application/json', ''],
    [
      'JSON silence with unfamiliar metadata',
      JSON.stringify({ text: '  ', request_id: 'req_123', status: 'ok' }),
      'application/json',
      ''
    ],
    ['headerless response with null error', JSON.stringify({ text: 'hello', error: null }), undefined, 'hello'],
    ['headerless silence with null error', JSON.stringify({ text: '', error: null }), undefined, ''],
    [
      'JSON response wrapping dictated literal JSON and metadata',
      JSON.stringify({ text: dictated, error: null, request_id: 'req_123' }),
      'application/json',
      dictated
    ],
    [
      'JSON response wrapping dictated JSON containing null error',
      JSON.stringify({ text: '{"text":"draft","error":null}', error: null }),
      'application/json',
      '{"text":"draft","error":null}'
    ],
    [
      'JSON double-encoded envelope with outer metadata wrapping dictated JSON',
      JSON.stringify({
        text: JSON.stringify({ text: dictated, usage: null, languages: [] }),
        request_id: 'req_123'
      }),
      'application/json',
      dictated
    ],
    [
      'plain-text response containing dictated JSON with extra keys',
      '{"text":"hello","extra":1}',
      'text/plain; charset=utf-8',
      '{"text":"hello","extra":1}'
    ]
  ])('handles %s', async (_label, body, contentType, expected) => {
    mockDesktopApi({ ok: true, stt: directStt, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(body, contentType ? { headers: { 'Content-Type': contentType } } : undefined))
    )

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe(expected)
  })

  it.each([JSON.stringify({ text: 'hello', error: 'bad request' }), JSON.stringify({ detail: 'invalid audio' })])(
    'still rejects provider error JSON %s before literal handling',
    async body => {
      mockDesktopApi({ ok: true, stt: directStt, tts: relay })
      vi.stubGlobal(
        'fetch',
        vi.fn(async () => new Response(body, { headers: { 'Content-Type': 'application/json' } }))
      )

      await expect(transcribeAudioClientDirect(new Blob(['x']))).rejects.toThrow(/transcription.*response/i)
    }
  )

  it('POSTs multipart to the provider and returns the transcript', async () => {
    mockDesktopApi({ ok: true, stt: directStt, tts: relay })

    const fetchMock = vi.fn(async () => new Response('  hello world  ', { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    const transcript = await transcribeAudioClientDirect(new Blob(['x'], { type: 'audio/webm' }))

    expect(transcript).toBe('hello world')

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe('https://api.groq.com/openai/v1/audio/transcriptions')
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer gsk_test')
    // A hung provider must not stall dictation forever: every STT upload carries a timeout signal.
    expect(init.signal).toBeInstanceOf(AbortSignal)

    const form = init.body as FormData
    expect(form.get('model')).toBe('whisper-large-v3-turbo')
    expect(form.get('language')).toBe('en')
    // json is the one value every OpenAI-compatible endpoint accepts; the body parser
    // still turns a bare-string response into the transcript.
    expect(form.get('response_format')).toBe('json')
  })

  it('relays a take whose OpenAI model was shut down, then asks the gateway again', async () => {
    const api = mockDesktopApi({ ok: true, stt: { ...directStt, provider: 'openai', model: 'whisper-1' }, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('{"error":{"message":"The model `whisper-1` has been deprecated"}}', { status: 404 }))
    )

    for (let take = 0; take < 2; take++) {
      await expect(transcribeAudioClientDirect(new Blob(['x'], { type: 'audio/webm' }))).rejects.toMatchObject({
        canRelay: true
      })
    }

    expect(api).toHaveBeenCalledTimes(2)
  })

  it('unwraps Mistral Voxtral JSON instead of dumping it into the composer', async () => {
    mockDesktopApi({
      ok: true,
      stt: {
        ...directStt,
        provider: 'mistral',
        base_url: 'https://api.mistral.ai/v1',
        model: 'voxtral-mini-latest',
        language: null
      },
      tts: relay
    })

    const voxtral = {
      model: 'voxtral-mini-latest',
      text: 'Hallo, bist du da?',
      language: null,
      segments: [],
      usage: { prompt_audio_seconds: 4, total_tokens: 388 },
      finish_reason: null
    }

    const fetchMock = vi.fn(async () => new Response(JSON.stringify(voxtral), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    expect(await transcribeAudioClientDirect(new Blob(['x'], { type: 'audio/webm' }))).toBe('Hallo, bist du da?')
  })

  it('returns null (relay) when the provider is not client-callable', async () => {
    mockDesktopApi({ ok: true, stt: relay, tts: relay })
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('treats a Whisper silence hallucination like the relay path: silence, not a turn (#126708)', async () => {
    const filter = {
      phrases: ['thank you', 'bye', 'you', 'the end'],
      repeat_regex: '^(?:thank you|thanks|bye|you|ok|okay|the end|[.,!\\s])+$'
    }

    mockDesktopApi({ ok: true, stt: { ...directStt, hallucination_filter: filter }, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Thank you.', { status: 200 }))
    )
    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('')

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('OK. OK. OK.', { status: 200 }))
    )
    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('')

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('The end', { status: 200 }))
    )
    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('')

    // A real utterance passes through untouched, and an older backend without
    // the filter never drops a transcript.
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Thanks, that fixed it', { status: 200 }))
    )
    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('Thanks, that fixed it')

    // Older backend: no hallucination_filter on the config → pass-through.
    clearVoiceClientConfigCache()
    mockDesktopApi({ ok: true, stt: directStt, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Thank you.', { status: 200 }))
    )
    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('Thank you.')
  })

  it('strips only trailing .! like the relay rstrip — internal punctuation is a real turn', () => {
    const filter = {
      phrases: ['thank you', 'bye', 'you', 'the end'],
      repeat_regex: '^(?:thank you|thanks|bye|you|ok|okay|the end|[.,!\\\\s])+$'
    }

    // Internal punctuation survives the strip, so `thank. you` is not the
    // phrase `thank you` — the relay keeps it as a real turn, and the
    // client-direct path must agree (wire parity).
    expect(isSttSilenceHallucination('thank. you', filter)).toBe(false)
    expect(isSttSilenceHallucination('Than-k you. thank! you', filter)).toBe(false)

    // Trailing punctuation is still stripped the way `rstrip('.!')` does.
    expect(isSttSilenceHallucination('Thank you.!', filter)).toBe(true)
    expect(isSttSilenceHallucination('The end...', filter)).toBe(true)
  })

  it('names the provider by the backend label, as the relay path does', async () => {
    mockDesktopApi({ ok: true, stt: { ...directStt, label: 'Groq' }, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ error: { message: 'Invalid API Key' } }), { status: 401 }))
    )

    await expect(transcribeAudioClientDirect(new Blob(['x']))).rejects.toThrow(
      'Groq STT error (HTTP 401): Invalid API Key'
    )
  })

  it('surfaces provider rejections instead of silently relaying', async () => {
    mockDesktopApi({ ok: true, stt: directStt, tts: relay })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ error: { message: 'invalid api key' } }), { status: 401 }))
    )

    await expect(transcribeAudioClientDirect(new Blob(['x']))).rejects.toThrow(/groq STT error.*invalid api key/)
  })

  it('speaks the xai wire shape', async () => {
    mockDesktopApi({
      ok: true,
      stt: {
        ...directStt,
        wire: 'xai-stt',
        provider: 'xai',
        base_url: 'https://api.x.ai/v1',
        model: 'grok-voice-transcribe-2.0'
      },
      tts: relay
    })

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ text: 'grok heard this' }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('grok heard this')

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe('https://api.x.ai/v1/stt')
    expect((init.body as FormData).get('format')).toBe('true')
    expect((init.body as FormData).get('model')).toBe('grok-voice-transcribe-2.0')
  })

  it('sends gpt-transcribe one languages[] field per configured code', async () => {
    mockDesktopApi({
      ok: true,
      stt: { ...directStt, provider: 'openai', model: 'gpt-transcribe', language: 'en, ko' },
      tts: relay
    })

    const fetchMock = vi.fn(async (_url: string, _init: RequestInit) => new Response('{"text":"ok"}', { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    await transcribeAudioClientDirect(new Blob(['x']))

    const form = fetchMock.mock.calls[0][1].body as FormData
    expect(form.getAll('languages[]')).toEqual(['en', 'ko'])
    expect(form.has('language')).toBe(false)
  })

  it('drops format=true on the xai wire when no language is set (xAI answers HTTP 400 otherwise)', async () => {
    mockDesktopApi({
      ok: true,
      stt: {
        ...directStt,
        wire: 'xai-stt',
        provider: 'xai',
        base_url: 'https://api.x.ai/v1',
        model: 'grok-voice-transcribe-2.0',
        language: ''
      },
      tts: relay
    })

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ text: 'auto detected' }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('auto detected')

    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect((init.body as FormData).has('format')).toBe(false)
    expect((init.body as FormData).has('language')).toBe(false)
  })

  it('speaks the elevenlabs wire shape with xi-api-key auth', async () => {
    mockDesktopApi({
      ok: true,
      stt: {
        ...directStt,
        wire: 'elevenlabs-stt',
        provider: 'elevenlabs',
        base_url: 'https://api.elevenlabs.io/v1',
        model: 'scribe_v2'
      },
      tts: relay
    })

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ text: 'scribe text' }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('scribe text')

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe('https://api.elevenlabs.io/v1/speech-to-text')
    expect((init.headers as Record<string, string>)['xi-api-key']).toBe('gsk_test')
    expect((init.body as FormData).get('model_id')).toBe('scribe_v2')
  })

  // ElevenLabs labels noises ("[clicking]") when the field is missing, so an older gateway that says
  // nothing about it still gets the relay's default.
  it.each([
    ['an older gateway', undefined, { tag_audio_events: 'false' }],
    [
      'a gateway with the settings',
      { diarize: 'false', tag_audio_events: 'true' },
      { diarize: 'false', tag_audio_events: 'true' }
    ]
  ])('sends elevenlabs the switches of %s', async (_name, extra_fields, sent) => {
    mockDesktopApi({
      ok: true,
      stt: {
        ...directStt,
        extra_fields,
        language: null,
        model: 'scribe_v2',
        provider: 'elevenlabs',
        wire: 'elevenlabs-stt'
      },
      tts: relay
    })
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ text: 'hi' }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    await transcribeAudioClientDirect(new Blob(['x']))

    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    const { file: _file, ...fields } = Object.fromEntries(init.body as FormData)
    expect(fields).toEqual({ model_id: 'scribe_v2', ...sent })
  })

  it('sends xai the configured switches, with the file as the last field', async () => {
    mockDesktopApi({
      ok: true,
      stt: { ...directStt, extra_fields: { diarize: 'true' }, model: 'm', provider: 'xai', wire: 'xai-stt' },
      tts: relay
    })
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ text: 'hi' }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    await transcribeAudioClientDirect(new Blob(['x']))

    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect([...(init.body as FormData).keys()]).toEqual(['model', 'language', 'diarize', 'file'])
  })

  it('keeps a configured stop phrase that reads like a silence hallucination', () => {
    const filter = { phrases: ['bye'], repeat_regex: '^(?:bye|[.!\\s])+$' }

    expect(isSttSilenceHallucination('Bye.', filter)).toBe(true)
    expect(isSttSilenceHallucination('Bye.', { ...filter, keep: ['bye'] })).toBe(false)
  })

  /** A fetch that only settles when its AbortSignal fires — a wedged STT endpoint. */
  function hangingFetch() {
    return vi.fn(
      (_url: string, init?: RequestInit) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
        })
    )
  }

  it('aborts a hanging transcription at the default 60 s instead of transcribing forever', async () => {
    vi.useFakeTimers()

    try {
      mockDesktopApi({ ok: true, stt: directStt, tts: relay })
      const fetchMock = hangingFetch()
      vi.stubGlobal('fetch', fetchMock)

      const pending = transcribeAudioClientDirect(new Blob(['x'], { type: 'audio/webm' }))
      const settled = vi.fn()

      pending.then(settled, settled)
      await vi.advanceTimersByTimeAsync(0)

      const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
      expect(init.signal).toBeInstanceOf(AbortSignal)

      await vi.advanceTimersByTimeAsync(59_000)
      expect(settled).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1_000)
      await expect(pending).rejects.toThrow(/Transcription timed out after 60s/)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe('provider address', () => {
  const directTts: DirectTtsConfig = {
    mode: 'direct',
    wire: 'openai-speech',
    provider: 'openai',
    base_url: 'https://api.openai.com/v1',
    api_key: 'sk_tts',
    model: 'tts-1',
    voice: 'nova',
    speed: null
  }

  const { host, hostname, origin, port, protocol } = window.location
  const otherPort = Number(port || 80) + 1

  beforeEach(() => clearVoiceClientConfigCache())

  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it.each([
    ['a relative path', '/api/audio'],
    ['a relative path with a query', 'api/audio?format='],
    ['an absolute address', `${origin}/v1`],
    ['an absolute address with a fragment', `${origin}/v1#`],
    ['an address in capitals with spaces around it', `  ${origin.toUpperCase()}/v1 `],
    ['an address with a user name', `${protocol}//me@${host}/v1`],
    ['an address with backslashes', `${protocol}\\\\${host}\\v1`],
    ['an address without the protocol', `//${host}/v1`],
    ['a path behind the protocol', `${protocol}api/audio`],
    ['a path behind the protocol and one slash', `${protocol}/api/audio`],
    ['an address with a line break in it', `${protocol}/\n/${host}/v1`],
    ['an empty address', ''],
    ['a missing address', undefined],
    ['an address of another kind', `blob:${origin}/v1`]
  ])("uses the relay when the provider address is the app's own: %s", async (_case, base_url) => {
    const flags = { preview: true, preview_conversation: false, streaming: true, streaming_conversation: true }
    mockDesktopApi({
      ok: true,
      stt: { ...directStt, ...flags, base_url },
      tts: { ...directTts, available: true, base_url, relay_available: true }
    })
    const fetchMock = vi.fn(async () => new Response('hello', { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBeNull()
    expect(await directTtsConfig()).toBeNull()
    expect(fetchMock).not.toHaveBeenCalled()
    // The gateway still offers live dictation and speech; the entry keeps no key or address.
    expect(await fetchVoiceClientConfig()).toEqual({
      stt: { mode: 'relay', ...flags },
      tts: { available: true, mode: 'relay' }
    })
  })

  it.each([
    ['can synthesize', { relay_available: true }, true],
    ['cannot synthesize', { relay_available: false }, false],
    ['does not say (older version)', {}, undefined]
  ])('takes relayed speech availability from the gateway: it %s', async (_case, reported, available) => {
    mockDesktopApi({
      ok: true,
      stt: { mode: 'relay' },
      tts: { ...directTts, ...reported, available: true, base_url: '/v1' }
    })

    const tts = (await fetchVoiceClientConfig())?.tts

    expect([tts?.mode, tts?.available]).toEqual(['relay', available])
  })

  it('counts http and https on the same host and port as one server on an https page', async () => {
    const { jsdom } = globalThis as unknown as { jsdom: { reconfigure: (options: { url: string }) => void } }
    const page = window.location.href
    jsdom.reconfigure({ url: 'https://hermes.example.com:9120/' })

    try {
      for (const [base_url, mode] of [
        ['http://hermes.example.com:9120/v1', 'relay'],
        ['https://hermes.example.com:9120/v1', 'relay'],
        ['http://127.0.0.1:8880/v1', 'direct'],
        ['https://hermes.example.com/v1', 'direct']
      ]) {
        clearVoiceClientConfigCache()
        mockDesktopApi({ ok: true, stt: { ...directStt, base_url }, tts: { ...directTts, base_url } })
        const config = await fetchVoiceClientConfig()

        expect([base_url, config?.stt.mode, config?.tts.mode]).toEqual([base_url, mode, mode])
      }
    } finally {
      jsdom.reconfigure({ url: page })
    }
  })

  it.each([
    ['another https host', 'https://speech.example.com/v1'],
    ['a local speech server on another port', `http://127.0.0.1:${otherPort}/v1`],
    ["the app's host on another port", `http://${hostname}:${otherPort}/v1/`]
  ])('calls the provider directly at %s', async (_case, base_url) => {
    const stt = { ...directStt, base_url, streaming: true }
    const tts = { ...directTts, available: true, base_url, relay_available: false }
    mockDesktopApi({ ok: true, stt, tts })
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response('hello', { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    expect(await fetchVoiceClientConfig()).toEqual({ stt, tts })
    expect(await transcribeAudioClientDirect(new Blob(['x']))).toBe('hello')
    await synthesizeSpeechClientDirect((await directTtsConfig())!, 'Hi.')

    const root = base_url.replace(/\/$/, '')
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([`${root}/audio/transcriptions`, `${root}/audio/speech`])
    expect(fetchMock.mock.calls.map(([, init]) => new Headers(init?.headers).get('Authorization'))).toEqual([
      'Bearer gsk_test',
      'Bearer sk_tts'
    ])
  })
})

describe('synthesizeSpeechClientDirect', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  const openaiTts: DirectTtsConfig = {
    mode: 'direct',
    wire: 'openai-speech',
    provider: 'openai',
    base_url: 'https://api.openai.com/v1',
    api_key: 'sk_tts',
    model: 'gpt-4o-mini-tts',
    voice: 'nova',
    speed: null
  }

  it.each([
    ['the rate the response reports', { 'X-Audio-Sample-Rate': '22050' }, 44_100, 22_050],
    ['a Content-Type rate', { 'Content-Type': 'audio/pcm; rate=16000' }, null, 16_000],
    ['tts.openai.pcm_sample_rate when the server says nothing', {}, 44_100, 44_100],
    ['24 kHz when nothing says otherwise', {}, null, 24_000]
  ])('a PCM stream plays at %s', async (_case, headers, configured, expected) => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(new Uint8Array([0, 0]), { headers, status: 200 }))
    )
    const rates: number[] = []
    const tts = { ...openaiTts, base_url: 'http://localhost:8880/v1', pcm_sample_rate: configured }

    for await (const _chunk of streamSpeechClientDirect(tts, 'Hi.', undefined, rate => rates.push(rate))) {
      // drain
    }

    expect(rates).toEqual([expected])
  })

  it('POSTs the openai speech shape and returns audio bytes', async () => {
    const bytes = new Uint8Array([1, 2, 3]).buffer

    const fetchMock = vi.fn(async () => new Response(bytes, { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    const audio = await synthesizeSpeechClientDirect(
      { ...openaiTts, extra_body: { consent_attestation: 'I own this voice' } },
      'Hello there.'
    )

    expect(new Uint8Array(audio)).toEqual(new Uint8Array([1, 2, 3]))

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe('https://api.openai.com/v1/audio/speech')

    const body = JSON.parse(String(init.body)) as Record<string, unknown>
    expect(body.model).toBe('gpt-4o-mini-tts')
    expect(body.voice).toBe('nova')
    expect(body.input).toBe('Hello there.')
    expect(body.speed).toBeUndefined()
    // Server-resolved tts.openai extras (consent_attestation for cloned voices) reach the wire.
    expect(body.consent_attestation).toBe('I own this voice')
  })

  it('speaks the elevenlabs tts shape with the voice in the path', async () => {
    const fetchMock = vi.fn(async () => new Response(new ArrayBuffer(4), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    await synthesizeSpeechClientDirect(
      {
        ...openaiTts,
        wire: 'elevenlabs-tts',
        provider: 'elevenlabs',
        base_url: 'https://api.elevenlabs.io/v1',
        model: 'eleven_turbo_v2',
        voice: 'voice123'
      },
      'Hi.'
    )

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe('https://api.elevenlabs.io/v1/text-to-speech/voice123')
    expect((init.headers as Record<string, string>)['xi-api-key']).toBe('sk_tts')
  })

  it('gives up on a provider that never answers after 60 s instead of speaking forever', async () => {
    vi.useFakeTimers()

    try {
      vi.stubGlobal(
        'fetch',
        vi.fn(
          (_url: string, init?: RequestInit) =>
            new Promise<Response>((_resolve, reject) => {
              init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
            })
        )
      )

      const pending = synthesizeSpeechClientDirect(openaiTts, 'Hi.')
      const settled = vi.fn()

      pending.then(settled, settled)
      await vi.advanceTimersByTimeAsync(59_000)
      expect(settled).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(1_000)
      await expect(pending).rejects.toThrow(/Speech synthesis timed out after 60s \(openai did not answer\)/)
    } finally {
      vi.useRealTimers()
    }
  })

  it('a stream that has started answering keeps playing past the 60 s answer deadline', async () => {
    vi.useFakeTimers()

    try {
      let signal: AbortSignal | undefined
      let push!: (chunk: Uint8Array) => void
      let end!: () => void

      vi.stubGlobal(
        'fetch',
        vi.fn(async (_url: string, init?: RequestInit) => {
          signal = init?.signal ?? undefined
          const body = new ReadableStream<Uint8Array>({
            start(controller) {
              push = chunk => controller.enqueue(chunk)
              end = () => controller.close()
            }
          })

          return new Response(body, { status: 200 })
        })
      )

      const chunks: Uint8Array[] = []
      const drained = (async () => {
        for await (const chunk of streamSpeechClientDirect(openaiTts, 'A long sentence.')) {
          chunks.push(chunk)
        }
      })()

      await vi.advanceTimersByTimeAsync(0)
      push(new Uint8Array([0, 0]))
      await vi.advanceTimersByTimeAsync(90_000)
      push(new Uint8Array([1, 1]))
      end()
      await drained

      expect(signal?.aborted ?? false).toBe(false)
      expect(chunks).toHaveLength(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it('throws on provider rejection', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('quota exceeded', { status: 429 }))
    )

    await expect(synthesizeSpeechClientDirect(openaiTts, 'Hi.')).rejects.toThrow(/openai TTS error.*429/)
  })
})

describe('transcriptFromOpenAiMultipartBody', () => {
  it('treats a JSON envelope with empty text as silence', () => {
    expect(transcriptFromOpenAiMultipartBody(JSON.stringify({ text: '  ', model: 'voxtral-mini-latest' }))).toBe('')
  })

  it('leaves a non-envelope JSON object intact', () => {
    expect(transcriptFromOpenAiMultipartBody('{"example":"spoken JSON"}')).toBe('{"example":"spoken JSON"}')
    expect(transcriptFromOpenAiMultipartBody('{not JSON}')).toBe('{not JSON}')
  })

  it('rejects a provider error instead of inserting it as dictation', () => {
    expect(() => transcriptFromOpenAiMultipartBody('{"error":"nope"}')).toThrow(/transcription.*response/i)
    expect(() => transcriptFromOpenAiMultipartBody('{"text":"hello","error":"bad"}', 'application/json')).toThrow(
      /transcription.*response/i
    )
  })

  it('extracts .text from JSON transport envelopes with additional metadata or empty text', () => {
    expect(
      transcriptFromOpenAiMultipartBody(
        JSON.stringify({ text: 'hello', request_id: 'req_1', status: 'ok' }),
        'application/json; charset=utf-8'
      )
    ).toBe('hello')
    expect(
      transcriptFromOpenAiMultipartBody(
        JSON.stringify({ text: 'hello', custom_meta: true }),
        'application/vnd.provider+json'
      )
    ).toBe('hello')
    expect(transcriptFromOpenAiMultipartBody(JSON.stringify({ text: '', error: null }), 'application/json')).toBe('')
    expect(
      transcriptFromOpenAiMultipartBody(JSON.stringify({ text: '  ', request_id: 'req_1' }), 'application/json')
    ).toBe('')
    expect(transcriptFromOpenAiMultipartBody(JSON.stringify({ text: 'hello', error: null }))).toBe('hello')
    expect(transcriptFromOpenAiMultipartBody(JSON.stringify({ text: '', error: null }))).toBe('')
    expect(transcriptFromOpenAiMultipartBody(JSON.stringify({ text: '', detail: null }))).toBe('')
  })

  it('keeps dictated literal JSON intact inside metadata-bearing envelopes and plain-text bodies', () => {
    const dictated = '{"text":"hello","extra":1}'
    expect(
      transcriptFromOpenAiMultipartBody(
        JSON.stringify({ text: dictated, error: null, request_id: 'req_1' }),
        'application/json'
      )
    ).toBe(dictated)
    expect(transcriptFromOpenAiMultipartBody(dictated, 'text/plain; charset=utf-8')).toBe(dictated)
    expect(transcriptFromOpenAiMultipartBody(dictated)).toBe(dictated)
  })

  it('unwraps a double-encoded JSON envelope (Bifrost gateway)', () => {
    const inner = JSON.stringify({
      text: "So I just tried Neufonic, and I'm genuinely impressed.",
      usage: { type: 'duration', seconds: 14 }
    })
    const body = JSON.stringify({ text: inner, extra_fields: { request_type: 'transcription' } })
    expect(transcriptFromOpenAiMultipartBody(body)).toBe("So I just tried Neufonic, and I'm genuinely impressed.")
    expect(transcriptFromOpenAiMultipartBody(JSON.stringify({ text: JSON.stringify({ text: ' ' }) }))).toBe('')
  })
})
