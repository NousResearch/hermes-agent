export interface SharedMetricsTranslations {
  consentTitle: string
  dialogTitle: string
  consentBody: string
  whatIsCollected: string
  collectedActivity: string
  collectedModels: string
  collectedNames: string
  collectedMilestones: string
  collectedReliability: string
  collectedUsage: string
  collectedMachine: string
  sending: string
  readDocs: string
  share: string
  off: string
  saveFailed: string
  sendLabel: string
  sendDesc: string
  unavailable: string
  stripBody: string
  stripReaskBody: string
  stripChoices: { share: string; off: string }
  stripDetails: string
  /** Portal-launched hosted Webapp only: its own opt-in, separate from shared metrics. */
  hostedReceipt: { title: string; body: string; allow: string; decline: string }
}
