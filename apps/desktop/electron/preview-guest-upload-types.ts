/** `files` and `origin` are what the backend decided on: these bytes, to this site. */
export interface PreviewUploadRequest {
  files: { path: string; sha256: string }[]
  origin: string
}

/** Without an error, the page has the files. */
export interface PreviewUploadResult {
  error?: string
}
