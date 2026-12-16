/** The empty chat's suggestion cards: pending offers from the agent's suggestion store. */
export interface SuggestionOffersCopy {
  /** Above the cards; also the list's accessible name. */
  title: string
  /** A one-off step's line: it opens a draft and never runs by itself. */
  stepLine: string
  /** An automation's line, with its schedule in words. */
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
  /** A job's review, shown on Schedule before anything is created. */
  reviewTitle: string
  instructionsLabel: string
  /** When there is no prompt (a script or skill-only job). */
  noInstructions: string
  whenLabel: string
  deliveryLabel: string
  /** Results stay on this computer. */
  deliveryLocal: string
  /** One resolved destination with its exact recipient (chat id). */
  deliveryTo: (place: string, recipient: string) => string
  /** A deliver value that resolves to no destination yet. */
  deliveryNowhere: (deliver: string) => string
  /** A deliver value this backend could not resolve; shown verbatim. */
  deliveryUnresolved: (deliver: string) => string
  /** An older backend sent no review: nothing can be scheduled from here. */
  deliveryUnknown: string
  otherLabel: string
  confirmSchedule: string
  cancelReview: string
  /** Scheduling was refused or failed; nothing was created. */
  scheduleFailed: string
}
