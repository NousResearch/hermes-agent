/** The empty chat's suggestion cards: pending offers from the agent's suggestion store. */
export interface SuggestionOffersCopy {
  /** Above the cards; also the list's accessible name. */
  title: string
  /** A one-off step's line: it opens a draft and never runs by itself. */
  stepLine: string
  /** An automation's line, with its schedule as stored. */
  jobLine: (schedule: string) => string
  /** Under a step its producer tied to a goal. */
  forGoal: (goal: string) => string
  openDraft: string
  schedule: string
  dismiss: string
  /** Below the cards when more are waiting. */
  showAll: (count: number) => string
  showFewer: string
  /** After a draft lands in the message box. */
  draftReady: string
  scheduled: (title: string) => string
  dismissFailed: string
  acceptFailed: string
}
