/** Opening a skill install link. */
export interface SkillDeepLinkCopy {
  installTitle: (name: string) => string
  installDescription: string
  installTo: string
  thisComputer: string
  installing: string
  installComplete: (name: string) => string
  destinationChanged: string
  installed: string
  source: string
}

/** Bots: reopening a gateway group by name or restored tab key (#140805). */
export interface LaunchDraftCopy {
  openedTitle: (source: string) => string
  opened: string
  slash: string
  keptTitle: string
  kept: (source: string) => string
  refusedTitle: (source: string) => string
  tooLarge: (limitKb: number) => string
  unreadable: string
}

export interface GatewayGroupOpenCopy {
  opening: string
  lookupFailed: string
  missing: string
}
