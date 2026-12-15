/** Webhooks page copy, and the routine a route may run instead of a new agent run. */
export interface WebhooksCopy {
  search: string
  loading: string
  loadFailed: string
  subscriptions: (count: number) => string
  hint: string
  empty: string
  disabledTitle: string
  disabledBody: string
  enable: string
  enabling: string
  enabled: (name: string) => string
  disabled: (name: string) => string
  enableRow: string
  disableRow: string
  delete: string
  deleting: string
  deleted: string
  deleteTitle: string
  deleteDescPrefix: string
  deleteDescSuffix: string
  deleteFailed: (name: string) => string
  toggleFailed: (name: string, enabled: boolean) => string
  newSubscription: string
  restarting: string
  restartNeeded: string
  restartGateway: string
  restartingGateway: string
  restartFailed: (detail: string) => string
  enabledRestarting: string
  all: string
  deliverOnly: string
  createdTitle: string
  createdSecretHint: string
  webhookUrl: string
  secretOnce: string
  done: string
  fieldName: string
  fieldNamePlaceholder: string
  fieldDescription: string
  fieldDescriptionPlaceholder: string
  fieldEvents: string
  fieldEventsPlaceholder: string
  fieldSkills: string
  fieldSkillsPlaceholder: string
  fieldDeliver: string
  fieldDeliverOnly: string
  fieldSignature: string
  fieldSignatureHint: string
  signatureOptions: Record<string, string>
  fieldPrompt: string
  fieldPromptPlaceholder: string
  nameRequired: string
  create: string
  creating: string
  created: string
  createFailed: (detail: string) => string
  copy: string
  deliverOptions: Record<string, string>
  routine: WebhookRoutineCopy
}

/** Webhooks: a route that runs an existing routine, and a routine's own incoming webhooks. */
export interface WebhookRoutineCopy {
  /** Create dialog: what each incoming event does. */
  destination: string
  destinationAgent: string
  destinationRoutine: string
  routine: string
  routinePlaceholder: string
  /** The profile has no routine to attach yet. */
  noRoutines: string
  routineRequired: string
  routineHint: string
  /** The route prompt, which a routine run receives as per-event context. */
  eventContext: string
  eventContextPlaceholder: string
  /** Detail row for a route that runs a routine; the id when that routine no longer exists. */
  runsRoutine: string
  missingRoutine: (id: string) => string
  /** Routine page: the webhooks that run this routine. */
  incomingTitle: string
  incomingPaused: string
  allEvents: string
  routeOff: string
  /** A read behind a picker or pane failed (not the same as an empty list). */
  listFailed: string
  /** The backend never confirmed it honours a routine target, so the option stays off. */
  routineUnsupported: string
  /** The backend answered a routine create without the binding; the saved route was turned off. */
  bindingRefused: (name: string) => string
  incomingFailed: string
}
