import type { PreviewUploadTranslations } from './types_preview_uploads'

export const enPreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'Stage a file for upload…',
  stagePickerTitle: 'Choose files the agent may upload',
  stagedTitle: 'Staged for upload',
  stagedMessage: names => `${names} — available to the agent for 10 minutes. You confirm each upload.`,
  stageRefused: names => `Not staged (unreadable or over 25 MB): ${names}`,
  consentTitle: 'Upload this file?',
  consentBody: (name, size, origin) => `The agent wants to send ${name} (${size}) to ${origin}.`,
  consentFingerprint: hash => `Fingerprint ${hash}`,
  consentNote: 'Only these exact bytes, only to this site, only once. A changed file or a different site asks again.',
  upload: 'Upload',
  dontUpload: "Don't upload"
}
