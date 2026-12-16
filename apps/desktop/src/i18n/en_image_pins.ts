import type { ImagePinsCopy } from './types_image_pins'

export const enImagePins: ImagePinsCopy = {
  markCorrections: 'Mark corrections',
  stopMarking: 'Stop marking corrections',
  addPinAtCenter: 'Add pin at center',
  pinLabel: number => `Pin ${number}`,
  pinNoteLabel: number => `Correction for pin ${number}`,
  pinNotePlaceholder: 'Describe the change at this spot…',
  removePin: number => `Remove pin ${number}`,
  placeHint: 'Click the image to place a pin. Arrow keys move a focused pin; Delete removes it.',
  hashing: 'Reading the image…',
  hashFailed: 'Could not read this image, so pins cannot be placed on it.',
  invalidated: 'The image changed, so the earlier pins were cleared.',
  approximate:
    'Edits are approximate: the model redraws the image, so areas near or beyond your pins may change too.',
  checkingSupport: 'Checking image editing support…',
  noBackend: 'Sending pinned corrections is not available in this version of Hermes yet.',
  providerCannotEdit: provider => `${provider} cannot edit images. Switch to a provider with image editing to send pins.`,
  supportError: 'Could not check whether image editing is available.',
  needNote: 'Write a correction for at least one pin.',
  send: count => (count === 1 ? 'Send 1 correction' : `Send ${count} corrections`),
  confirmTitle: (count, provider, model) =>
    count === 1 ? `Send 1 correction to ${provider} (${model})?` : `Send ${count} corrections to ${provider} (${model})?`,
  confirmSend: 'Send',
  cancel: 'Cancel',
  sending: 'Sending…',
  sent: 'Corrections sent.',
  sendFailed: message => `Could not send corrections: ${message}`,
  sourceNotLocal: 'Only an image file saved by Hermes can be edited with pins.',
  noProfile: 'Could not tell which agent this chat belongs to, so the edit cannot be routed.',
  providerMissing: provider => `The image backend ${provider} is configured but not installed.`,
  sourceChanged: 'The image file changed since the pins were placed, so they were cleared. Place them again.',
  staleTarget: 'The image backend changed. Review the new one and confirm again.',
  resultReady: 'Edited image',
  saveResult: 'Save edited image',
  pinLimit: (max: number) => `Up to ${max} pins per edit.`,
  noteLimit: (max: number) => `Notes are limited to ${max} characters.`
}
