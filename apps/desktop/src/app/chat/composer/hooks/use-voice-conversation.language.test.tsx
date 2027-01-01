// What Voice Chat says around the answer ("One moment.") is in the language the user speaks, whatever
// the interface's is. Real catalogs; speech in and out are stand-ins.
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider, type Locale } from '@/i18n'
import { loadBundledCatalog } from '@/i18n/catalog'
import { $autoSpeakReplies } from '@/store/voice-prefs'

import type { MicRecording } from './use-mic-recorder'
import { useVoiceConversation } from './use-voice-conversation'

const mocks = vi.hoisted(() => ({
  playSpeechText: vi.fn(async (_text: string, _options: unknown) => true)
}))

vi.mock('@/lib/voice-barge-in', () => ({ monitorSpeechDuringPlayback: () => vi.fn() }))
vi.mock('@/lib/voice-playback', () => ({
  markVoicePlaybackInterrupted: vi.fn(),
  playSpeechText: mocks.playSpeechText,
  startSpeechStream: vi.fn(async () => null),
  stopVoicePlayback: vi.fn(),
  takeVoicePlaybackInterrupted: vi.fn(() => false)
}))
vi.mock('@/lib/thinking-sound', () => ({ startThinkingSound: vi.fn(), stopThinkingSound: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const micHandle = {
  cancel: vi.fn(),
  start: vi.fn(async () => undefined),
  stop: vi.fn<() => Promise<MicRecording | null>>(async () => null)
}

vi.mock('./use-mic-recorder', async () => ({
  openSharedMic: (await import('@/test/fake-shared-mic')).openFakeSharedMic,
  useMicRecorder: () => ({ handle: micHandle, levelStore: { get: () => 0, listen: () => () => undefined } })
}))

/** A call in an app whose interface is `locale`; each `ask` is one turn, up to its first spoken line. */
async function call(locale: Locale) {
  await loadBundledCatalog(locale as 'en')
  await loadBundledCatalog('es')
  const turn = { busy: false, said: '' }

  const hook = renderHook(
    () =>
      useVoiceConversation({
        activeToolLabel: () => null,
        busy: turn.busy,
        consumePendingResponse: vi.fn(),
        enabled: true,
        onSubmit: vi.fn(async () => {
          turn.busy = true
          hook.rerender()
        }),
        onTranscribeAudio: async () => turn.said,
        pendingResponse: () => null
      }),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <I18nProvider configClient={null} initialLocale={locale}>
          {children}
        </I18nProvider>
      )
    }
  )

  await act(async () => {
    await hook.result.current.start()
  })

  const ask = async (said: string) => {
    await waitFor(() => expect(hook.result.current.status).toBe('listening'))
    mocks.playSpeechText.mockClear()
    turn.said = said
    micHandle.stop.mockResolvedValueOnce({ audio: new Blob(['q']), durationMs: 900, heardSpeech: true })
    await act(async () => {
      hook.result.current.stopTurn()
    })
    await waitFor(() => expect(mocks.playSpeechText).toHaveBeenCalled(), { timeout: 5_000 })

    return mocks.playSpeechText.mock.calls[0][0]
  }

  /** The turn ended without a reply: the call listens again. */
  const answered = () =>
    act(async () => {
      turn.busy = false
      hook.rerender()
    })

  return { answered, ask }
}

beforeEach(() => {
  $autoSpeakReplies.set(true)
  vi.clearAllMocks()
})

afterEach(() => {
  $autoSpeakReplies.set(false)
  cleanup()
})

describe('the spoken acknowledgement', () => {
  it.each([
    ['en', 'What is the weather like in Lisbon tomorrow', 'One moment.'],
    ['de', 'Wie wird das Wetter morgen in Lissabon', 'Einen Moment.'],
    ['fr', 'Quel temps fera-t-il demain à Lisbonne', 'Un instant.'],
    ['es', '¿Qué tiempo hará mañana en Lisboa?', 'Un momento.'],
    ['it', 'Che tempo farà domani a Lisbona', 'Un momento.'],
    ['ja', '明日のリスボンの天気を教えて', '少々お待ちください。'],
    ['ru', 'Какая завтра погода в Лиссабоне', 'Секунду.'],
    ['zh', '明天里斯本的天气怎么样', '请稍等。'],
    ['ar', 'كيف سيكون الطقس غداً في لشبونة', 'لحظة واحدة.']
  ])('is in the language spoken (%s), with an English interface', async (_language, said, line) => {
    const { ask } = await call('en')

    expect(await ask(said)).toBe(line)
  })

  it.each([
    ['de', 'What is the weather like in Lisbon tomorrow', 'One moment.'],
    // Nothing tells the language, or the app has no lines in it: the interface's.
    ['de', 'Los Angeles', 'Einen Moment.'],
    ['es', 'Você pode procurar voos para Lisboa amanhã', 'Un momento.'],
    // The interface says which Chinese its user reads, and kanji alone is no Chinese.
    ['zh-hant', '明天里斯本的天气怎么样', '請稍等。'],
    ['ja', '東京 天気', '少々お待ちください。'],
    // One foreign word is not the language of the sentence, nor a Latin one that of a Japanese sentence.
    ['en', 'What does 猫 mean in this file', 'One moment.'],
    ['en', 'iPhoneの天気はどうですか', '少々お待ちください。'],
    ['en', 'Reserva una mesa para dos por favor', 'Un momento.'],
    ['en', 'Какво ще е времето утре', 'One moment.']
  ] as [Locale, string, string][])('with the interface in %s, "%s" gets "%s"', async (locale, said, line) => {
    const { ask } = await call(locale)

    expect(await ask(said)).toBe(line)
  })

  it.each([
    ['OK', 'Un momento.'],
    ['Wat is het weer in Amsterdam', 'One moment.'],
    ['오늘 서울 날씨는 어때요', 'One moment.'],
    ['Como está o tempo em Lisboa amanhã', 'One moment.'],
    ['Is Los Angeles near Las Vegas?', 'Un momento.'],
    ['Please find a cheap hotel in London', 'One moment.']
  ])('after a Spanish turn, "%s" gets "%s"', async (said, line) => {
    const { ask, answered } = await call('en')

    expect(await ask('¿Qué tiempo hará mañana en Lisboa?')).toBe('Un momento.')
    await answered()
    expect(await ask(said)).toBe(line)
  })

  it.each([
    ['en', 'Wie wird das Wetter morgen in Lissabon', 'Set a timer for five minutes', 'One moment.'],
    ['de', 'What is the weather like in Lisbon tomorrow', 'Was steht in der Datei', 'Einen Moment.'],
    ['fr', 'What is the weather like in Lisbon tomorrow', 'Résume le contenu du fichier', 'Un instant.'],
    ['en', 'What is the weather like in Lisbon tomorrow', 'Quanto tempo manca per arrivare', 'Un momento.'],
    ['en', '明日のリスボンの天気を教えて', '请帮我查询明天北京的天气', '请稍等。'],
    ['en', '明日のリスボンの天気を教えて', '明天里斯本的天气怎么样', '请稍等。'],
    ['en', '明日のリスボンの天気を教えて', '東京 天気', '少々お待ちください。']
  ] as [Locale, string, string, string][])(
    'interface in %s, after "%s": "%s" gets "%s"',
    async (locale, before, said, line) => {
      const { ask, answered } = await call(locale)

      await ask(before)
      await answered()
      // A catalog not in memory yet loads while the first line is due.
      await loadBundledCatalog('zh')
      expect(await ask(said)).toBe(line)
    }
  )
})
