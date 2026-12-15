export interface ImageBriefCopy {
  menuItem: string
  title: string
  description: string
  shapeLabel: string
  shapeNames: Record<'landscape' | 'portrait' | 'square', string>
  shapeUnset: string
  textLabel: string
  textPlaceholder: string
  textHint: string
  referenceLabel: string
  referencePlaceholder: string
  optional: string
  starterLabel: string
  starterNone: string
  starterNames: Record<'banner' | 'infographic' | 'poster' | 'product-shot' | 'social-post', string>
  backendLabel: string
  backendValue: (provider: string, model: string) => string
  backendNone: string
  backendShapes: (shapes: string) => string
  providerSize: string
  converted: (intent: string, shape: string, size: string) => string
  statusDraft: string
  statusConfirmed: string
  statusNeedsReconfirm: string
  statusEdited: string
  changedTarget: (pinned: string, active: string) => string
  unsavedHint: string
  save: string
  confirm: string
  confirmChanged: string
  clear: string
  working: string
  loadFailed: string
  draftOnly: string
  resolved: (shape: string, size: string) => string
  resolvedUnset: (shape: string, size: string) => string
  resolvedDefault: string
  staleWarning: string
  unreadable: string
  clearConfirm: string
  clearUnreadableConfirm: string
}
