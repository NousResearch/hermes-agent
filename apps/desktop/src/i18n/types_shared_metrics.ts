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
  /** Settings › Privacy: what the configured route's vendor documents, apart from usage stats. */
  dataUse: {
    title: string
    intro: string
    chats: string
    chatsValue: string
    training: string
    retention: string
    notByDefault: string
    trains: string
    depends: string
    unknown: string
    days: (days: number) => string
    source: string
    controls: string
    noRoute: string
    unverified: string
  }
}
