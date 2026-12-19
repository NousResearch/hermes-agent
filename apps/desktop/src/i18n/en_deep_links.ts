import type { GatewayGroupOpenCopy, LaunchDraftCopy, SkillDeepLinkCopy } from './types_deep_links'

export const enSkillDeepLink: SkillDeepLinkCopy = {
  installTitle: (name: string) => `Install “${name}”?`,
  installDescription: 'This skill will be available in new sessions. Only install sources you trust.',
  installTo: 'Install to',
  thisComputer: 'This computer',
  installing: 'Installing…',
  installComplete: (name: string) => `“${name}” installed`,
  destinationChanged: 'The destination changed. Close this dialog and open the install link again.',
  installed: 'Installed',
  source: 'Source'
}

export const enGatewayGroupOpen: GatewayGroupOpenCopy = {
  opening: 'Opening group chat…',
  lookupFailed: 'Could not look up this group on the gateway. Try again.',
  missing: 'This group chat no longer exists.'
}

export const enLaunchDraft: LaunchDraftCopy = {
  openedTitle: (source: string) => `Draft from ${source}`,
  opened: 'Not sent. Review it, then press Send.',
  slash: 'Not sent. It starts with a slash command, so sending it runs that command.',
  keptTitle: 'Kept your unsent message',
  kept: (source: string) => `The draft from ${source} was not added. Send or clear this message, then open the draft again.`,
  refusedTitle: (source: string) => `Draft from ${source} not opened`,
  tooLarge: (limitKb: number) => `It is larger than ${limitKb} KB. Shorten it and try again.`,
  unreadable: 'It could not be read as text.'
}
