import type { Translations } from '@/i18n/types'

/** The app's own lines Voice Chat says aloud around Hermes' answer. */
export type SpokenLines = Pick<
  Translations['notifications']['voice'],
  | 'ackCode'
  | 'ackDefault'
  | 'ackSteer'
  | 'ackWeb'
  | 'fullAnswerInChat'
  | 'progressCode'
  | 'progressCodeLater'
  | 'progressDefault'
  | 'progressDefaultLater'
  | 'progressRead'
  | 'progressReadLater'
  | 'progressSearch'
  | 'progressSearchLater'
>

/** The app has no Italian interface: the lines Voice Chat says while Hermes works. */
export const itSpokenLines: SpokenLines = {
  ackCode: 'Ci sto lavorando.',
  ackDefault: 'Un momento.',
  ackSteer: 'Va bene, lo aggiungo.',
  ackWeb: 'Controllo subito.',
  fullAnswerInChat: 'La risposta completa è nella chat.',
  progressCode: 'Ci sto ancora lavorando, sto sistemando i dettagli.',
  progressCodeLater: 'Sto ancora lavorando, metto insieme il tutto.',
  progressDefault: 'Ci sto ancora lavorando.',
  progressDefaultLater: "Ci sono ancora sopra, ci vuole un po' di tempo.",
  progressRead: 'Sto ancora cercando, leggo i dettagli.',
  progressReadLater: 'Sto ancora leggendo, raccolgo le cose importanti.',
  progressSearch: 'Sto ancora cercando, guardo le fonti.',
  progressSearchLater: 'Sto ancora cercando, confronto quello che ho trovato.'
}
