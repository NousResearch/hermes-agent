import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import { isSttSilenceHallucination } from './voice-client-direct'
import {
  interceptsTypedVoiceStop,
  isVoiceRequestWords,
  isVoiceStatusQuestion,
  isVoiceStopCommand,
  withoutStatusQuestions
} from './voice-stop-word'

// The CLI, TUI and gateway run the same table (tests/speech/test_voice_stop_phrase.py).
const sharedCases = JSON.parse(
  readFileSync(resolve(__dirname, '../../../../tests/fixtures/voice_stop_phrases.json'), 'utf8')
) as { phrases: string[]; said: string; stop: boolean }[]

describe('isVoiceStopCommand', () => {
  it.each(sharedCases)('$phrases, "$said" → $stop', ({ phrases, said, stop }) => {
    expect(isVoiceStopCommand(said, { mode: 'custom', phrases })).toBe(stop)
    // The made-up-words filter keeps exactly what ends the chat: this one would drop everything else.
    expect(isSttSilenceHallucination(said, { keep: phrases, phrases: [], repeat_regex: '^' })).toBe(!stop)
  })

  it('matches bare stop commands', () => {
    for (const phrase of ['stop', 'Stop', 'STOP', 'stop.', 'stop!', ' stop ', 'stop…']) {
      expect(isVoiceStopCommand(phrase, { mode: 'default' })).toBe(true)
    }
  })

  it('matches multi-word stop phrases', () => {
    for (const phrase of [
      'stop listening',
      'stop it',
      'please stop',
      'stop please',
      "that's all",
      'that is all',
      'never mind',
      'nevermind',
      'end conversation',
      'end the conversation',
      'goodbye',
      'bye',
      'cancel'
    ]) {
      expect(isVoiceStopCommand(phrase, { mode: 'default' })).toBe(true)
    }
  })

  it('matches stop commands addressed to Hermes', () => {
    for (const phrase of ['hermes stop', 'hey hermes stop', 'hey hermes, stop', 'ok stop', 'okay stop']) {
      expect(isVoiceStopCommand(phrase, { mode: 'default' })).toBe(true)
    }
  })

  it('does NOT match substantive requests that merely contain "stop"', () => {
    for (const phrase of [
      'stop the docker container',
      'how do I stop a running process',
      'can you stop the deployment',
      'stop the music and play something else',
      "don't stop now",
      'the bus stop is closed'
    ]) {
      expect(isVoiceStopCommand(phrase, { mode: 'default' })).toBe(false)
    }
  })

  it('does not match bare address words or empty input', () => {
    for (const phrase of ['', '  ', 'hermes', 'hey hermes', 'ok', 'okay', 'hey']) {
      expect(isVoiceStopCommand(phrase, { mode: 'default' })).toBe(false)
    }
  })

  it('honours configured voice.stop_phrases in any language (#117801)', () => {
    const config = { mode: 'custom' as const, phrases: ['отбой', 'стоп', 'stop'] }

    expect(isVoiceStopCommand('отбой', config)).toBe(true)
    expect(isVoiceStopCommand('Стоп!', config)).toBe(true)
    expect(isVoiceStopCommand('hermes отбой', config)).toBe(true)
    expect(isVoiceStopCommand('stop the docker container', config)).toBe(false)
    // Built-in English extras are NOT active when the key is set.
    expect(isVoiceStopCommand('goodbye', config)).toBe(false)
  })

  it('matches configured phrases regardless of Unicode form and script punctuation (#117801)', () => {
    const config = { mode: 'custom' as const, phrases: ['отбой', 'стоп', '停止'] }

    // Whisper can emit decomposed (NFD) Cyrillic: "й" as "и" + combining breve.
    expect(isVoiceStopCommand('Отбой.'.normalize('NFD'), config)).toBe(true)
    expect(isVoiceStopCommand('«Стоп»', config)).toBe(true)
    expect(isVoiceStopCommand('停止。', config)).toBe(true)
    expect(isVoiceStopCommand('стоп машина', config)).toBe(false)
  })

  it('matches the built-in list with typographic apostrophes', () => {
    expect(isVoiceStopCommand('That’s all.', { mode: 'default' })).toBe(true)
  })

  it('disables spoken stop when voice.stop_phrases is an empty list', () => {
    expect(isVoiceStopCommand('stop', { mode: 'disabled' })).toBe(false)
    expect(isVoiceStopCommand('отбой', { mode: 'disabled' })).toBe(false)
  })
})

describe('interceptsTypedVoiceStop', () => {
  it('intercepts a typed bare stop command while the conversation is active', () => {
    for (const text of ['stop', 'Stop.', 'never mind', 'hey hermes, stop']) {
      expect(interceptsTypedVoiceStop(true, text)).toBe(true)
    }
  })

  it('never intercepts when the voice conversation is inactive', () => {
    for (const text of ['stop', 'never mind', 'goodbye']) {
      expect(interceptsTypedVoiceStop(false, text)).toBe(false)
    }
  })

  it('passes through substantive messages during a conversation', () => {
    for (const text of ['stop the docker container', 'how do I stop a process', 'hello']) {
      expect(interceptsTypedVoiceStop(true, text)).toBe(false)
    }
  })

  it('passes through when attachments ride along (real payload)', () => {
    expect(interceptsTypedVoiceStop(true, 'stop', 1)).toBe(false)
  })
})

describe('isVoiceStatusQuestion', () => {
  it('matches a whole-utterance question about how the task is going', () => {
    for (const phrase of [
      'How far along are you?',
      'How far on are you',
      'How far are you',
      "how's it going?",
      'So, how is that coming along?',
      'Are you done yet?',
      'Is it finished?',
      'Any update?',
      "What's the status?",
      'Still working on it?',
      'How much longer?'
    ]) {
      expect(isVoiceStatusQuestion(phrase)).toBe(true)
    }
  })

  it('does not match a request or a question about something else', () => {
    for (const phrase of [
      'How far is it to Muir Woods?',
      'How is the weather going to be on Sunday?',
      'Are you done with the hike plan? Then email it to Sam.',
      'Any update on the Warriors game?',
      'And save it to a file called hike plan dot md'
    ]) {
      expect(isVoiceStatusQuestion(phrase)).toBe(false)
    }
  })

  it('matches the same question in other languages, said whole (HADESK-1410)', () => {
    for (const phrase of [
      'Wie weit bist du?',
      'Bist du fertig?',
      'Wie lange dauert das noch?',
      'Où en es-tu ?',
      'Ça avance ?',
      '¿Cuánto falta?',
      '还要多久？',
      '還要多久?',
      '进度怎么样？',
      '進度如何？'
    ]) {
      expect(isVoiceStatusQuestion(phrase)).toBe(true)
    }
  })

  it('keeps a request a request beside all those questions (HADESK-1410)', () => {
    for (const said of ['好的，改成星期三', '还要多久才能到机场？', '수요일로 바꿔줘']) {
      expect(isVoiceStatusQuestion(said)).toBe(false)
      expect(isVoiceRequestWords(said)).toBe(true)
    }

    for (const said of ['job.status', '.gitignore', 'okay thanks, now change it to Wednesday']) {
      expect(isVoiceStatusQuestion(said)).toBe(false)
    }
  })

  it('does not match a real request that shares the words (HADESK-1410)', () => {
    for (const phrase of [
      'Wie weit ist es bis Muir Woods?',
      'Wie lange dauert der Flug nach Berlin?',
      '¿Cuánto falta para la cena?',
      '还要多久才能到机场？',
      'Où en es-tu dans le livre?'
    ]) {
      expect(isVoiceStatusQuestion(phrase)).toBe(false)
    }
  })

  it('matches several status questions said in one breath (HADESK-1410)', () => {
    for (const said of [
      '还要多久？进度怎么样？',
      '还要多久？ 进度怎么样？',
      "How's it going? Are you done yet?",
      'Wie weit bist du? Bist du fertig?'
    ]) {
      expect(isVoiceStatusQuestion(said)).toBe(true)
      expect(isVoiceRequestWords(said)).toBe(false)
    }
  })

  it('is not a status question once the turn also says what to change (HADESK-1410)', () => {
    const said = '换成星期三。还要多久？'

    expect(isVoiceStatusQuestion(said)).toBe(false)
    expect(isVoiceRequestWords(said)).toBe(true)
    expect(withoutStatusQuestions(said)).toBe('换成星期三。')

    expect(isVoiceStatusQuestion("Thanks. Swap Paris for Rome. How's it going?")).toBe(false)
  })

  it('matches everyday status questions in Japanese, Korean and Chinese (HADESK-1410)', () => {
    for (const said of [
      'あとどのくらいですか',
      'まだかかりますか',
      'もう終わりましたか',
      '끝났나요?',
      '다 됐어?',
      '얼마나 남았어요',
      '진행 상황 어때?'
    ]) {
      expect(isVoiceStatusQuestion(said)).toBe(true)
      expect(isVoiceRequestWords(said)).toBe(false)
      expect(withoutStatusQuestions(said)).toBe('')
    }
  })

  it('matches a status question with no pause before it (HADESK-1410)', () => {
    for (const said of ['好的，还要多久？', '好的还要多久', 'はい、まだかかる？', '还要多久？谢谢！']) {
      expect(isVoiceStatusQuestion(said)).toBe(true)
      expect(isVoiceRequestWords(said)).toBe(false)
      expect(withoutStatusQuestions(said)).toBe('')
    }
  })

  it('matches a status question that ends on a Chinese particle (HADESK-1410)', () => {
    for (const said of ['还要多久呢？', '进度怎么样呢？', '好了没呀？']) {
      expect(isVoiceStatusQuestion(said)).toBe(true)
      expect(isVoiceRequestWords(said)).toBe(false)
      expect(withoutStatusQuestions(said)).toBe('')
    }
  })

  it('matches a chained reaction, particle and question (HADESK-1410)', () => {
    const said = '好的，还要多久呢？谢谢！'

    expect(isVoiceStatusQuestion(said)).toBe(true)
    expect(isVoiceRequestWords(said)).toBe(false)
    expect(withoutStatusQuestions(said)).toBe('')
  })

  it('matches a status question said after a reaction or stray punctuation (HADESK-1410)', () => {
    for (const said of [
      "Thanks. How's it going?",
      'Okay. How is it going?',
      '好的。还要多久？',
      "... How's it going?",
      '还要多久？ ...',
      '。还要多久？'
    ]) {
      expect(isVoiceStatusQuestion(said)).toBe(true)
      expect(isVoiceRequestWords(said)).toBe(false)
      // Nothing of it is left for Hermes: the empty string is what `notForHermes` reads.
      expect(withoutStatusQuestions(said)).toBe('')
    }
  })
})

describe('isVoiceRequestWords', () => {
  it('counts the words of a script that writes no spaces (HADESK-1410)', () => {
    for (const said of [
      '改成星期三',
      '不是明天，是後天',
      '改成星期三。',
      '水曜日に変更して',
      'お昼ご飯はいらない',
      '내일로 바꿔줘'
    ]) {
      expect(isVoiceRequestWords(said)).toBe(true)
    }
  })

  it('counts a run of Latin letters between wide characters (HADESK-1410)', () => {
    for (const said of ['PDF转Word', 'CSV转JSON', 'Docker和K8s', '把这个PDF转成Word']) {
      expect(isVoiceRequestWords(said)).toBe(true)
    }

    expect(isVoiceRequestWords('Word')).toBe(false)
  })

  it('counts a decomposed syllable once (HADESK-1410)', () => {
    for (const said of ['응'.normalize('NFD'), 'では'.normalize('NFD'), 'がが'.normalize('NFD')]) {
      expect(isVoiceRequestWords(said)).toBe(false)
    }

    expect(isVoiceRequestWords('이걸로 바꿔줘'.normalize('NFD'))).toBe(true)
  })

  it('keeps several whole reactions in a row a reaction (HADESK-1410)', () => {
    for (const said of [
      '好的，谢谢。',
      '好的 了解',
      '谢谢 明白',
      '好的谢谢',
      'はい、わかりました',
      'はい ありがとう',
      '네 감사합니다',
      'okay thanks, got it'
    ]) {
      expect(isVoiceRequestWords(said)).toBe(false)
    }

    for (const said of ['好的，改成星期三', 'はい、水曜日に変更して', 'okay thanks, now change it to Wednesday']) {
      expect(isVoiceRequestWords(said)).toBe(true)
    }
  })

  it('keeps English word counting as it was', () => {
    for (const said of ['stop the docker container', 'change it to Wednesday', 'send that to Sam']) {
      expect(isVoiceRequestWords(said)).toBe(true)
    }

    for (const said of ['okay', 'thanks', 'got it', 'do it', 'Okay.', 'Thanks!', 'nice one']) {
      expect(isVoiceRequestWords(said)).toBe(false)
    }
  })

  it('does not take a short reaction in another language for a request (HADESK-1410)', () => {
    for (const said of [
      '好的',
      '好的。',
      '嗯',
      '嗯嗯',
      '了解',
      '了解了',
      '知道了',
      '明白',
      '明白了',
      '我明白了',
      '了解しました',
      '謝謝',
      '谢谢',
      '谢谢您',
      'はい',
      'うん',
      'わかりました',
      '了解です',
      'ありがとう',
      'ありがとうございます',
      '알겠습니다',
      '감사합니다',
      '좋아요',
      '맞아요',
      '承知いたしました',
      'わかりましたよ',
      '好的呀',
      '知道了啊',
      '好吧，谢谢',
      '好吧，知道了',
      '好的呀，谢谢！'
    ]) {
      expect(isVoiceRequestWords(said)).toBe(false)
    }
  })

  it('is not a request when it is a stop phrase or a status question (HADESK-1410)', () => {
    for (const said of ['還要多久？', 'Wie weit bist du?', '¿Cuánto falta?', 'stop']) {
      expect(isVoiceRequestWords(said)).toBe(false)
    }
  })
})

describe('withoutStatusQuestions', () => {
  it('splits sentences at full-width terminators, spaced or not (HADESK-1410)', () => {
    expect(withoutStatusQuestions('换成星期三。还要多久？')).toBe('换成星期三。')
    expect(withoutStatusQuestions('还要多久？换成星期三。')).toBe('换成星期三。')
    expect(withoutStatusQuestions('水曜日に変更して。あとどのくらい？')).toBe('水曜日に変更して。')
    expect(withoutStatusQuestions('进度怎么样？换成星期四。')).toBe('换成星期四。')
  })

  it('keeps the separators of what it keeps', () => {
    expect(withoutStatusQuestions('换成星期三。还要多久？换成星期四。')).toBe('换成星期三。换成星期四。')
    expect(withoutStatusQuestions('改成星期三。')).toBe('改成星期三。')
    // Spaced or not: no separator is invented or lost between the sentences that stay.
    expect(withoutStatusQuestions('改成星期三。谢谢！')).toBe('改成星期三。谢谢！')
    expect(withoutStatusQuestions("Rome. How's it going? Then email it.")).toBe('Rome. Then email it.')
  })

  it('leaves dotted names, paths and leading punctuation alone (HADESK-1410)', () => {
    for (const text of [
      'Use api.chat.example.com for the call.',
      'Check .gitignore before you commit it',
      'Check ./status.md',
      '.env',
      '... swap Paris for Rome'
    ]) {
      expect(withoutStatusQuestions(text)).toBe(text)
    }

    expect(withoutStatusQuestions("Use api.chat.example.com for the call. How's it going?")).toBe(
      'Use api.chat.example.com for the call.'
    )
  })

  it('leaves the request when a status question rides along in one breath (HADESK-1410)', () => {
    const said = '换成星期三。还要多久？'

    expect(isVoiceRequestWords(said)).toBe(true)
    expect(withoutStatusQuestions(said)).toBe('换成星期三。')
  })

  it('still splits Latin sentences after a full stop', () => {
    expect(withoutStatusQuestions("Actually swap Paris for Rome. How's it going?")).toBe(
      'Actually swap Paris for Rome.'
    )
    expect(withoutStatusQuestions("How's it going? Swap Paris for Rome.")).toBe('Swap Paris for Rome.')
    expect(withoutStatusQuestions('Swap Paris for Rome.')).toBe('Swap Paris for Rome.')
  })
})
