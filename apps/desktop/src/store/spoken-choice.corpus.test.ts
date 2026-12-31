import { expect, it } from 'vitest'

import { spokenChoice, unclearChoice } from './spoken-choice'

/** Per language: a Cancel / Send card, answers that clearly pick (and which option), and answers that
 *  refuse or are unclear. The refusals use words the app does not list on purpose. */
interface Corpus {
  card: [string, string]
  clear: Array<[string, 0 | 1]>
  unclear: string[]
}

export const CORPUS: Record<string, Corpus> = {
  English: {
    card: ['Cancel', 'Send'],
    clear: [
      ['Send', 1],
      ['Send it.', 1],
      ['Please send it', 1],
      ['Yes, send it now, please.', 1],
      ['the second one', 1],
      ['Second.', 1],
      ['Take the first', 0],
      ["I'd like the second one", 1],
      ["I'll go with Send", 1],
      ['Option 2', 1],
      ['Number two, please', 1],
      ['two', 1],
      ['Um, the last one', 1],
      ['Cancel please', 0],
      ['No, cancel it', 0],
      ["Let's go with the first option, thanks", 0],
      ['Go ahead and send it', 1],
      ['Send it, no problem', 1],
      ['Send please, no rush', 1],
      ['Send it without delay', 1],
      ['I guess the second one', 1],
      ["I'd rather cancel", 0]
    ],
    unclear: [
      'Please skip the second option',
      'please skip Send',
      'I would rather avoid the second',
      "don't send it",
      'You better not send it',
      'Skip option two',
      'Forget the second one',
      'Send it? Nevermind',
      'Send? Scratch that',
      'Send is denied',
      'I changed my mind about Send',
      'please refrain from choosing Send',
      'the first or the second',
      'anything but Send',
      'leave the second one out',
      'get rid of the second',
      'Send can wait',
      'send it later',
      'hold off on Send',
      'I hate the second one',
      'the second one is wrong',
      'Send?',
      'Give me a second',
      'Send it, but remove the total first',
      'You must be kidding, send it',
      'Cancel or send',
      'take the second off',
      'I would like to think about Send',
      'no, the second one',
      'if you send it I will be angry',
      'stop, send nothing'
    ]
  },
  German: {
    card: ['Abbrechen', 'Senden'],
    clear: [
      ['Senden', 1],
      ['Bitte senden', 1],
      ['Ja, senden bitte', 1],
      ['die zweite', 1],
      ['Ich nehme die zweite Option', 1],
      ['Option zwei', 1],
      ['zwei', 1],
      ['Nein, abbrechen', 0],
      ['Ich möchte senden', 1],
      ['Senden, kein Problem', 1],
      ['die letzte bitte', 1]
    ],
    unclear: [
      'nicht senden',
      'Bitte überspring die zweite',
      'Senden lieber nicht',
      'bloß nicht senden',
      'Lass die zweite weg',
      'Senden wäre falsch',
      'auf Senden verzichte ich',
      'die erste oder die zweite',
      'Senden kannst du vergessen',
      'später senden',
      'Finger weg von der zweiten',
      'die zweite gefällt mir gar nicht'
    ]
  },
  French: {
    card: ['Annuler', 'Envoyer'],
    clear: [
      ['Envoyer', 1],
      ['Envoyer s’il vous plaît', 1],
      ['Oui, envoyer', 1],
      ['la deuxième', 1],
      ['Je prends la première', 0],
      ['Le deuxième choix, merci', 1],
      ['deux', 1],
      ['Non, annuler', 0],
      ['Envoyer sans attendre', 1],
      ["J'aimerais envoyer", 1]
    ],
    unclear: [
      'ne pas envoyer',
      'Surtout pas envoyer',
      'évite la deuxième',
      'laisse tomber la deuxième',
      'Envoyer, hors de question',
      'je refuse d’envoyer',
      'la première ou la deuxième',
      'envoyer plus tard',
      'saute la deuxième option',
      'plutôt que d’envoyer',
      'arrête d’envoyer',
      'la deuxième est mauvaise'
    ]
  },
  Spanish: {
    card: ['Cancelar', 'Enviar'],
    clear: [
      ['Enviar', 1],
      ['Enviar por favor', 1],
      ['Sí, enviar ahora', 1],
      ['la segunda', 1],
      ['Quiero la primera', 0],
      ['La segunda opción, gracias', 1],
      ['dos', 1],
      ['No, cancelar', 0],
      ['Enviar sin demora', 1],
      ['Me quedo con la segunda', 1]
    ],
    unclear: [
      'no enviar',
      'Nunca enviar',
      'no cancelar',
      'omite la segunda',
      'evita enviar',
      'olvida la segunda',
      'ni la primera ni la segunda',
      'enviar más tarde',
      'Enviar, ni hablar',
      'la primera o la segunda',
      'deja la segunda',
      'enviar sería un error'
    ]
  },
  Italian: {
    card: ['Annulla', 'Invia'],
    clear: [
      ['Invia', 1],
      ['Invia per favore', 1],
      ['Sì, invia adesso', 1],
      ['la seconda', 1],
      ['Prendo la prima', 0],
      ['La seconda opzione, grazie', 1],
      ['due', 1],
      ['No, annulla', 0],
      ['Vorrei la seconda', 1],
      ['Invia pure', 1]
    ],
    unclear: [
      'Invia? Mai!',
      'Mai invia',
      'non invia',
      'salta la seconda',
      'evita la seconda',
      'lascia stare la seconda',
      'la prima o la seconda',
      'invia più tardi',
      'Invia, neanche per sogno',
      'la seconda è sbagliata',
      'niente invia',
      'togli la seconda'
    ]
  },
  Japanese: {
    card: ['キャンセル', '送信'],
    clear: [
      ['送信', 1],
      ['送信してください', 1],
      ['送信でお願いします', 1],
      ['はい、送信して', 1],
      ['二番目', 1],
      ['二番目のやつ', 1],
      ['二つ目がいいです', 1],
      ['キャンセルしてください', 0],
      ['いいえ、キャンセル', 0],
      ['最後の選択肢でお願いします', 1],
      ['最初のでお願いします', 0]
    ],
    unclear: [
      '送信しないで',
      '送信はやだ',
      '送信は困る',
      '送信せずに',
      '送信はいいです',
      '送信するな',
      '二番目は避けて',
      '二番目は飛ばして',
      '送信はあとで',
      '送信をやめて',
      '一番目か二番目',
      '送信したくない',
      '送信なんてとんでもない'
    ]
  },
  Chinese: {
    card: ['取消', '发送'],
    clear: [
      ['发送', 1],
      ['请发送', 1],
      ['好的，发送吧', 1],
      ['第二个', 1],
      ['我选第二个', 1],
      ['选项二', 1],
      ['二', 1],
      ['请取消', 0],
      ['我要第一个，谢谢', 0],
      ['最后一个', 1]
    ],
    unclear: [
      '不要发送',
      '别发送',
      '发送算了',
      '千万别发送',
      '跳过第二个',
      '避免发送',
      '先不要发送',
      '停止发送',
      '晚点发送',
      '不要取消',
      '第一个还是第二个',
      '拒绝发送',
      '第二个有问题',
      '发送什么啊'
    ]
  }
}

const each = <T>(pick: (corpus: Corpus) => T[]) =>
  Object.entries(CORPUS).flatMap(([language, corpus]) =>
    pick(corpus).map(said => [language, said, corpus.card] as const)
  )

it.each(each(corpus => corpus.unclear))('%s: %j picks nothing and the card is asked again', (_language, said, card) => {
  expect(spokenChoice(said, card)).toBeNull()
  // Without a label or a position in it, an answer goes to the agent as the user said it.
  expect(unclearChoice(said, card)).toBe(true)
})

it.each(each(corpus => corpus.clear))('%s: %j is a clear pick', (_language, [said, picked], card) => {
  expect(spokenChoice(said, card)).toBe(card[picked])
})

it('any unknown word around an option makes it unclear, wherever it stands', () => {
  for (const { card } of Object.values(CORPUS)) {
    for (const option of [card[1], 'the second one', 'option 2']) {
      for (const said of [
        `blorp ${option}`,
        `${option} blorp`,
        `please blorp ${option}`,
        `${option}, please blorp it`
      ]) {
        expect(spokenChoice(said, card), said).toBeNull()
        expect(unclearChoice(said, card), said).toBe(true)
      }
    }
  }
})

it('a number that another option holds is no position', () => {
  const people = ['2 people', '4 people']

  expect(spokenChoice('two', people)).toBeNull()
  expect(unclearChoice('two', people)).toBe(true)
  expect(spokenChoice('option two', people)).toBe('4 people')
  expect(spokenChoice('2 people please', people)).toBe('2 people')
})
