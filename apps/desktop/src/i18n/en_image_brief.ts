import type { ImageBriefCopy } from './types_image_brief'

export const enImageBrief: ImageBriefCopy = {
  menuItem: 'Image brief…',
  title: 'Image brief',
  description:
    'A draft of what the next image should look like. Nothing is generated from here: ask for the image in chat when you are ready.',
  shapeLabel: 'Shape',
  shapeNames: { landscape: 'Landscape', square: 'Square', portrait: 'Portrait' },
  shapeUnset: 'Not set',
  textLabel: 'Text to keep exactly',
  textPlaceholder: 'e.g. SUMMER SALE',
  textHint: 'Kept in this draft only: mention it in chat if the image needs it.',
  referenceLabel: 'Reference image',
  referencePlaceholder: 'Path or URL',
  optional: '(optional)',
  starterLabel: 'Starter',
  starterNone: 'None',
  starterNames: {
    poster: 'Poster',
    'social-post': 'Social post',
    infographic: 'Infographic',
    'product-shot': 'Product shot',
    banner: 'Banner'
  },
  backendLabel: 'Active image backend',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: 'No image backend is configured',
  backendShapes: shapes => `Renders: ${shapes}`,
  providerSize: 'provider size',
  converted: (intent, shape, size) => `This backend cannot render ${intent} images: it will use ${shape} (${size}).`,
  statusDraft: 'Draft, not confirmed',
  statusConfirmed: 'Confirmed for this backend',
  statusNeedsReconfirm: 'Backend changed since you confirmed',
  statusEdited: 'Edited since you confirmed: confirm again before the next image',
  changedTarget: (pinned, active) =>
    `Confirmed for ${pinned}. The active backend is now ${active}. Image generation is paused until you confirm the new target or clear the brief.`,
  unsavedHint: 'Save your edits before confirming.',
  save: 'Save draft',
  confirm: 'Confirm target',
  confirmChanged: 'Confirm new target',
  clear: 'Clear brief',
  working: 'Working…',
  loadFailed: 'Could not load the image brief from this backend.',
  draftOnly:
    'Text, reference and starter are draft notes only: they are not sent to the model or the image backend. Confirming pins only the backend, shape and size below.',
  resolved: (shape, size) => `Will render: ${shape} (${size})`,
  resolvedUnset: (shape, size) => `Shape not set: will render ${shape} (${size})`,
  resolvedDefault: 'Will render at the backend’s default shape and size',
  staleWarning:
    'The brief or the image backend changed before your confirmation arrived. Nothing was confirmed: review the updated details, then confirm again.',
  unreadable: 'The saved image brief is damaged and can’t be read. Clear it to start a new one.',
  clearConfirm: 'Clear the saved image brief? This can’t be undone.',
  clearUnreadableConfirm: 'Clear the damaged image brief? Its contents can’t be recovered, and this can’t be undone.'
}
