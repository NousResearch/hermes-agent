import { describe, expect, it } from 'vitest'

import { cancelsTaskElsewhere } from './voice-fixed-phrases'
import { promisesWork } from './voice-live-promise'
import { isVoiceRequestWords, isVoiceTaskCancel, withoutStatusQuestions } from './voice-stop-word'

describe('a promise outside English', () => {
  it.each([
    'Ich schaue nach.',
    'Ich schau kurz nach …',
    'Je vérifie ça tout de suite.',
    'Lo busco ahora mismo.',
    'Controllo subito.',
    'お調べします。',
    'Сейчас посмотрю.',
    '我来查一下。',
    'سأتحقق من ذلك الآن.'
  ])('%s', reply => {
    expect(promisesWork(reply)).toBe(true)
  })

  // More words, an ability, an offer, a wait, a question, a quotation or an answer: not one.
  it.each([
    'Ich schaue nach Hause.',
    'Ich schaue nach, wenn du willst.',
    'Ich schaue nach. Es regnet.',
    'Soll ich nachsehen?',
    'Wir schauen nach.',
    '„Ich schaue nach.“',
    'Einen Moment bitte.',
    'Moment.',
    'Une minute.',
    'Je regarde la mer.',
    'Lo reviso si te interesa.',
    'Controllo solo se desideri.',
    'このアプリはデータを保存します。',
    'Проверяю, ответ сорок два.',
    '我会写中文。',
    '我来查一下，是三点整。',
    'سأبحث إن شئت.'
  ])('not %s', reply => {
    expect(promisesWork(reply)).toBe(false)
  })
})

describe('calling the task off outside English', () => {
  it.each([
    'Abbrechen!',
    'Annule, s’il te plaît.',
    '¡Cancela!',
    'Annulla',
    'キャンセルして。',
    'Отмена',
    '取消。',
    'إلغاء'
  ])('%s', said => {
    expect(cancelsTaskElsewhere(said)).toBe(true)
  })

  it.each([
    'Abbrechen?',
    'Abgebrochen?',
    'Sag „Stopp“',
    '„Stopp“',
    'Sag mal abbrechen',
    'Nicht abbrechen',
    'Annulla la prenotazione da Nopa',
    'Скажи «отмена»',
    '请问取消？',
    '不要取消',
    'ちょっと質問、キャンセル？'
  ])('not %s', said => {
    expect(cancelsTaskElsewhere(said) || isVoiceTaskCancel(said)).toBe(false)
  })
})

it('nothing else the user says in another language is dropped or taken for a request', () => {
  // Spanish asks how the task is going with these words too: the question goes to the voice, the
  // request in front of it stays.
  expect(withoutStatusQuestions('Traduce esto al inglés. ¿Cómo vas?')).toBe('Traduce esto al inglés.')
  // A question that is not about the task is part of the request.
  const dictated = 'Traduce esto al inglés. ¿Dónde está la estación?'

  expect(withoutStatusQuestions(dictated)).toBe(dictated)
  expect(['了解しました', '我明白了'].filter(isVoiceRequestWords)).toEqual([])
})
