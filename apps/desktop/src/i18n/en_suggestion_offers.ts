import type { SuggestionOffersCopy } from './types_suggestion_offers'

export const enSuggestionOffers: SuggestionOffersCopy = {
  title: 'Suggestions',
  stepLine: 'One-off step. Opens a draft you send yourself.',
  jobLine: (schedule: string) => `Repeats on a schedule: ${schedule}`,
  forGoal: (goal: string) => `For your goal: ${goal}`,
  openDraft: 'Open draft',
  schedule: 'Schedule',
  dismiss: 'Dismiss',
  showAll: (count: number) => `Show all ${count}`,
  showFewer: 'Show fewer',
  draftReady: 'The draft is in the message box. Edit it and send, or clear it to cancel. Nothing has run.',
  scheduled: (title: string) => `Set up “${title}”. It runs on its schedule.`,
  dismissFailed: "Couldn't dismiss that suggestion. Try again.",
  acceptFailed: "Couldn't open that suggestion. Try again."
}
