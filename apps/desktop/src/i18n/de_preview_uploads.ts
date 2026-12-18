import type { PreviewUploadTranslations } from './types_preview_uploads'

export const dePreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'Datei zum Hochladen bereitstellen…',
  stagePickerTitle: 'Dateien wählen, die der Agent hochladen darf',
  stagedTitle: 'Zum Hochladen bereitgestellt',
  stagedMessage: names => `${names} – 10 Minuten für den Agenten verfügbar. Jeden Upload bestätigst du selbst.`,
  stageRefused: names => `Nicht bereitgestellt (nicht lesbar oder über 25 MB): ${names}`,
  consentTitle: 'Diese Datei hochladen?',
  consentBody: (name, size, origin) => `Der Agent möchte ${name} (${size}) an ${origin} senden.`,
  consentFingerprint: hash => `Fingerabdruck ${hash}`,
  consentNote:
    'Nur genau diese Bytes, nur an diese Website, nur einmal. Eine geänderte Datei oder eine andere Website fragt erneut.',
  upload: 'Hochladen',
  dontUpload: 'Nicht hochladen'
}
