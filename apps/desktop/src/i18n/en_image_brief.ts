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
  textHint: 'Shown word for word in the image.',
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
  loadFailed: 'Could not load the image brief from this backend.'
}
