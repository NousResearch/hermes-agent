/** Lightbox correction pins: mark spots on an image, then send one batch for an edit. */
export interface ImagePinsCopy {
  markCorrections: string
  stopMarking: string
  addPinAtCenter: string
  pinLabel: (number: number) => string
  pinNoteLabel: (number: number) => string
  pinNotePlaceholder: string
  removePin: (number: number) => string
  placeHint: string
  hashing: string
  hashFailed: string
  invalidated: string
  approximate: string
  checkingSupport: string
  noBackend: string
  recipientUnsupported: string
  providerCannotEdit: (provider: string) => string
  supportError: string
  needNote: string
  send: (count: number) => string
  confirmTitle: (count: number, provider: string, model: string) => string
  confirmSend: string
  cancel: string
  sending: string
  sent: string
  sendFailed: (message: string) => string
  sourceNotLocal: string
  noProfile: string
  providerMissing: (provider: string) => string
  sourceChanged: string
  staleTarget: string
  resultReady: string
  saveResult: string
  pinLimit: (max: number) => string
  noteLimit: (max: number) => string
  toolLabel: string
  toolPins: string
  toolBrush: string
  brushHint: string
  brushPaint: string
  brushErase: string
  brushUndo: string
  brushRedo: string
  brushRemove: string
  brushConfirm: (provider: string, model: string) => string
  brushReadFailed: string
  brushTooLarge: (megapixels: string) => string
  brushEmpty: string
  brushOriginalKept: string
  brushSent: string
  brushSourceChanged: string
}
