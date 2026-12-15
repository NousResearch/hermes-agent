import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const enSuggestionOffers: SuggestionOffersCopy = {
  title: 'Suggestions',
  stepLine: 'One-off step. Opens a draft you send yourself.',
  jobLine: (schedule: string) => `Automation · ${schedule}`,
  forGoal: (goal: string) => `For your goal: ${goal}`,
  openDraft: 'Open draft',
  schedule: 'Schedule',
  dismiss: 'Dismiss',
  showAll: (count: number) => `Show all ${count}`,
  showFewer: 'Show fewer',
  draftReady: 'Opened as a draft below. Nothing runs until you send it; clear it to cancel.',
  scheduled: (title: string) => `Set up “${title}”. It runs on its schedule.`,
  dismissFailed: "Couldn't dismiss that suggestion. Try again.",
  acceptFailed: "Couldn't open that suggestion. Try again."
}
