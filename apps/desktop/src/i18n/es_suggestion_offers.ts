import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const esSuggestionOffers: SuggestionOffersCopy = {
  title: 'Sugerencias',
  stepLine: 'Paso puntual. Abre un borrador que envías tú.',
  jobLine: (schedule: string) => `Se repite según un horario: ${schedule}`,
  forGoal: (goal: string) => `Para tu objetivo: ${goal}`,
  openDraft: 'Abrir borrador',
  schedule: 'Programar',
  dismiss: 'Descartar',
  showAll: (count: number) => `Ver las ${count}`,
  showFewer: 'Ver menos',
  draftReady:
    'El borrador está en el cuadro de mensaje. Edítalo y envíalo, o bórralo para cancelar. No se ha ejecutado nada.',
  scheduled: (title: string) => `«${title}» está lista. Se ejecutará según su horario.`,
  dismissFailed: 'No se pudo descartar la sugerencia. Inténtalo de nuevo.',
  acceptFailed: 'No se pudo abrir la sugerencia. Inténtalo de nuevo.'
}
