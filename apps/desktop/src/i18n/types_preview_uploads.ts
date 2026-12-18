/** Copy for staging files the in-app Browser may upload, and the per-file, per-site confirmation. */
export interface PreviewUploadTranslations {
  stageMenu: string
  stagePickerTitle: string
  stagedTitle: string
  stagedMessage: (names: string) => string
  stageRefused: (names: string) => string
  consentTitle: string
  consentBody: (name: string, size: string, origin: string) => string
  consentFingerprint: (hash: string) => string
  consentNote: string
  upload: string
  dontUpload: string
}
