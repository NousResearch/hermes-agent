import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const frSuggestionOffers: SuggestionOffersCopy = {
  title: 'Suggestions',
  stepLine: 'Étape ponctuelle. Ouvre un brouillon que vous envoyez vous-même.',
  jobLine: (schedule: string) => `Automatisation · ${schedule}`,
  forGoal: (goal: string) => `Pour votre objectif : ${goal}`,
  openDraft: 'Ouvrir le brouillon',
  schedule: 'Planifier',
  dismiss: 'Ignorer',
  showAll: (count: number) => `Tout afficher (${count})`,
  showFewer: 'Afficher moins',
  draftReady: 'Ouvert en brouillon ci-dessous. Rien ne s’exécute avant que vous l’envoyiez ; effacez-le pour annuler.',
  scheduled: (title: string) => `« ${title} » est en place. Elle s’exécutera selon son horaire.`,
  dismissFailed: 'Impossible d’ignorer cette suggestion. Réessayez.',
  acceptFailed: 'Impossible d’ouvrir cette suggestion. Réessayez.'
}
