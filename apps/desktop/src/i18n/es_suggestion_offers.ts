import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const esSuggestionOffers: SuggestionOffersCopy = {
  title: 'Sugerencias',
  stepLine: 'Paso puntual. Abre un borrador que envías tú.',
  jobLine: (schedule: string) => `Automatización · ${schedule}`,
  forGoal: (goal: string) => `Para tu objetivo: ${goal}`,
  openDraft: 'Abrir borrador',
  schedule: 'Programar',
  dismiss: 'Descartar',
  showAll: (count: number) => `Ver las ${count}`,
  showFewer: 'Ver menos',
  draftReady: 'Abierto como borrador abajo. No se ejecuta nada hasta que lo envíes; bórralo para cancelar.',
  scheduled: (title: string) => `«${title}» está lista. Se ejecutará según su horario.`,
  dismissFailed: 'No se pudo descartar la sugerencia. Inténtalo de nuevo.',
  acceptFailed: 'No se pudo abrir la sugerencia. Inténtalo de nuevo.'
}
