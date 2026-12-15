import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const deSuggestionOffers: SuggestionOffersCopy = {
  title: 'Vorschläge',
  stepLine: 'Einmaliger Schritt. Öffnet einen Entwurf, den du selbst sendest.',
  jobLine: (schedule: string) => `Automatisierung · ${schedule}`,
  forGoal: (goal: string) => `Für dein Ziel: ${goal}`,
  openDraft: 'Entwurf öffnen',
  schedule: 'Planen',
  dismiss: 'Verwerfen',
  showAll: (count: number) => `Alle ${count} anzeigen`,
  showFewer: 'Weniger anzeigen',
  draftReady: 'Als Entwurf unten geöffnet. Nichts läuft, bis du ihn sendest; lösche ihn zum Abbrechen.',
  scheduled: (title: string) => `„${title}“ ist eingerichtet. Es läuft nach seinem Zeitplan.`,
  dismissFailed: 'Der Vorschlag konnte nicht verworfen werden. Versuche es erneut.',
  acceptFailed: 'Der Vorschlag konnte nicht geöffnet werden. Versuche es erneut.'
}
