import { describe, expect, it } from 'vitest'

import { repeatsCard, spokenChoice, unclearChoice } from './spoken-choice'

const tables = ['Book the 7 pm table', 'Book the 8 pm table', 'Keep looking']
const send = ['Cancel', 'Send']

describe('A refusal never picks the option it refuses (#176125)', () => {
  it.each<[string, string[]]>([
    ["don't send it", send],
    ['dont send it', send],
    ['Please do not send it yet', send],
    ['no, not the second one', send],
    ['No, option 2', send],
    ['no, two', send],
    ['no, the second one', send],
    ['neither the first nor the second', send],
    ['anything but Send', send],
    ['never send', send],
    ['send? no', send],
    ['send... wait', send],
    ["don't cancel", send],
    ["don't cancel, send it", send],
    ['No.', send],
    ["No, don't", send],
    ["don't send later", ['Send', 'Send later']],
    ['not later', ['Send', 'Send later']],
    ["don't send the email", ['Send the email now', 'Keep the draft']],
    // German, French, Spanish, with the refusal before or after the verb.
    ['nicht senden', ['Abbrechen', 'Senden']],
    ['Nein, senden Sie das nicht, senden ist falsch', ['Abbrechen', 'Senden']],
    ['auf keinen Fall senden', ['Abbrechen', 'Senden']],
    ['nein', ['Abbrechen', 'Senden']],
    ['ne pas envoyer', ['Annuler', 'Envoyer']],
    ['Non, n’envoyer rien, pas envoyer', ['Annuler', 'Envoyer']],
    ['non merci', ['Annuler', 'Envoyer']],
    ['no enviar', ['Cancelar', 'Enviar']],
    ['no cancelar', ['Cancelar', 'Enviar']],
    ['nunca enviar eso', ['Cancelar', 'Enviar']],
    // The app's other languages.
    ['не отправить', ['Отмена', 'Отправить']],
    ['لا إرسال', ['إلغاء', 'إرسال']],
    ['不要发送', ['取消', '发送']],
    ['不要傳送', ['取消', '傳送']],
    ['送信しないで', ['キャンセル', '送信']]
  ])('%j keeps the card open', (said, choices) => {
    expect(spokenChoice(said, choices)).toBeNull()
    expect(unclearChoice(said, choices)).toBe(true)
  })

  it.each<[string, string[]]>([
    ['Cancel or send', send],
    ['One second', send],
    ['on second thought', send],
    ['no problem', ['Yes', 'No']],
    ['no, the first one', ['Yes', 'No']]
  ])('%j is no clear pick either', (said, choices) => {
    expect(spokenChoice(said, choices)).toBeNull()
    expect(unclearChoice(said, choices)).toBe(true)
  })
})

describe('A clear choice is taken at once', () => {
  it.each<[string, string[], string]>([
    ['Send', send, 'Send'],
    ['please send it', send, 'Send'],
    ['CANCEL!', send, 'Cancel'],
    ['cancel please', send, 'Cancel'],
    ['the second one', send, 'Send'],
    ['Option 2', send, 'Send'],
    ['two', send, 'Send'],
    ['The second one.', tables, 'Book the 8 pm table'],
    ['option 3', tables, 'Keep looking'],
    ['Number one please', tables, 'Book the 7 pm table'],
    ['the last', tables, 'Keep looking'],
    ['keep looking I guess', tables, 'Keep looking'],
    // Labels that refuse by themselves.
    ["Don't send", ["Don't send", 'Send'], "Don't send"],
    ['do not send', ["Don't send", 'Send'], "Don't send"],
    ['dont send it', ["Don't send", 'Send'], "Don't send"],
    ["No, don't send it", ["Don't send", 'Send'], "Don't send"],
    ['send it', ["Don't send", 'Send'], 'Send'],
    ['Nein, nicht senden', ['Nicht senden', 'Senden'], 'Nicht senden'],
    ['Ne pas envoyer', ['Ne pas envoyer', 'Envoyer'], 'Ne pas envoyer'],
    ['no enviar', ['No enviar', 'Enviar'], 'No enviar'],
    ['the no sugar one', ['No sugar', 'With sugar'], 'No sugar'],
    ['Not now.', ['Not now', 'Send'], 'Not now'],
    // A plain no when that is an option.
    ['No, thanks', ['Yes', 'No'], 'No'],
    ["no, don't", ['Yes', 'No'], 'No'],
    ['Nein, auf keinen Fall', ['Ja', 'Nein'], 'Nein'],
    // One label inside another.
    ['Paris, Texas.', ['Paris', 'Paris, Texas'], 'Paris, Texas'],
    ['Paris', ['Paris', 'Paris, Texas'], 'Paris'],
    ['the one in Paris Texas please', ['Paris', 'Paris, Texas'], 'Paris, Texas'],
    ['send later please', ['Send', 'Send later'], 'Send later'],
    ['bitte senden', ['Abbrechen', 'Senden'], 'Senden'],
    ['请发送', ['取消', '发送'], '发送']
  ])('%j of %j is %j', (said, choices, picked) => {
    expect(spokenChoice(said, choices)).toBe(picked)
  })
})

it.each<[string, string[]]>([
  ['somewhere quieter', tables],
  ['none of those', tables],
  ["I don't know", ['Yes', 'No']],
  ['Tuesday in the afternoon', send]
])('%j is an answer of its own, not a pick', (said, choices) => {
  expect(spokenChoice(said, choices)).toBeNull()
  expect(unclearChoice(said, choices)).toBe(false)
})

describe('The card hearing itself while it is read', () => {
  const read = 'I have not chosen anything. Send the invoice to Dana? Your options: 1, Cancel; 2, Send.'
  const readJa = '請求書を送りますか？ 選択肢: 1, キャンセル; 2, 送信。'

  it.each([
    [read, read, send],
    ['send the invoice to Dana', read, send],
    ['have not chosen anything send the voice to Dana', read, send],
    ['your options one cancel', 'Your options one, Cancel; two, Send.', send],
    ['2, Send', read, send],
    ['請求書を送りますか', readJa, ['キャンセル', '送信']]
  ])('%j is its own text', (said, text, choices) => {
    expect(repeatsCard(said, text, choices)).toBe(true)
  })

  it.each([
    ['Send', read, send],
    ['Send it.', read, send],
    ["Don't send it.", read, send],
    ['the second one', read, send],
    ['Send it to Dana please', read, send],
    ['No, do not send the money', read, send],
    ['Book the 8 pm table', 'Which one? 1, Book the 7 pm table; 2, Book the 8 pm table; 3, Keep looking.', tables],
    ['送信', readJa, ['キャンセル', '送信']],
    ['送信しないで', readJa, ['キャンセル', '送信']],
    ['Send the invoice to Dana?', '', send]
  ])('%j is an answer', (said, text, choices) => {
    expect(repeatsCard(said, text, choices)).toBe(false)
  })
})

it('"cancel that" on a card without that option is an answer of the user\'s own', () => {
  expect(unclearChoice('Cancel that.', ['Paris', 'Rome'])).toBe(false)
  expect(spokenChoice('Cancel that.', send)).toBe('Cancel')
})
