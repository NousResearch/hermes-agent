/** Where a download from the in-app browser stands. `review` waits for the person; nothing has
 *  reached the Downloads folder until `saved`. */
export type PreviewDownloadState = 'discarded' | 'failed' | 'review' | 'saved' | 'saving'

export type PreviewDownloadAction = 'discard' | 'save'

/** What the in-app browser asked to download, as the review card shows it. */
export interface PreviewDownloadView {
  id: string
  /** The preview guest (`<webview>` webContents id) that started it. */
  guestId: number
  filename: string
  mimeType: string
  /** Bytes the server announced; 0 when it did not say. */
  totalBytes: number
  /** Host that actually serves the file (the last hop of any redirect). */
  sourceHost: string
  /** Host the download started from when a redirect moved it elsewhere, else null. */
  redirectedFrom: null | string
  /** Files that can run code (programs, installers, scripts, shortcuts): never opened, saved only
   *  on an explicit "Keep anyway". */
  active: boolean
  state: PreviewDownloadState
  /** File name in the Downloads folder once saved (it may gain a " (1)" suffix). */
  savedName?: string
}

export interface PreviewDownloadBridge {
  decide: (id: string, action: PreviewDownloadAction) => Promise<boolean>
  /** Show a saved download in the system file manager. Downloads are never opened. */
  reveal: (id: string) => Promise<boolean>
  /** Drop a settled download (saved, discarded, failed) from Electron's records. */
  forget: (id: string) => Promise<boolean>
  onChange: (callback: (view: PreviewDownloadView) => void) => () => void
}
