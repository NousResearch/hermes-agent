import { atom } from 'nanostores'

import type { PreviewDownloadAction, PreviewDownloadView } from '../../electron/preview-download-types'

/** Downloads the in-app browser started, by id, as Electron last reported them. Electron owns the
 *  file and the decision state; this window only mirrors it until the person dismisses a card. */
export const $previewDownloads = atom<Record<string, PreviewDownloadView>>({})

/** Guests (`<webview>` webContents ids) with a preview pane mounted in this window. A download
 *  whose guest is gone (its tab popped out, closed or docked again as a new guest) still belongs
 *  to this window, so the window-level queue shows it instead. */
export const $mountedPreviewGuests = atom<ReadonlySet<number>>(new Set())

export function mountPreviewGuest(guestId: number): () => void {
  $mountedPreviewGuests.set(new Set($mountedPreviewGuests.get()).add(guestId))

  return () => {
    const next = new Set($mountedPreviewGuests.get())
    next.delete(guestId)
    $mountedPreviewGuests.set(next)
  }
}

let unsubscribe: (() => void) | null = null

/** Mirror Electron's download reports into `$previewDownloads`. Idempotent; a shell without the
 *  bridge (a browser-served Desktop) has no in-app browser downloads to review. */
export function watchPreviewDownloads(): void {
  const bridge = window.hermesDesktop?.previewDownloads

  if (unsubscribe || !bridge) {
    return
  }

  unsubscribe = bridge.onChange(view => {
    $previewDownloads.set({ ...$previewDownloads.get(), [view.id]: view })
  })
}

export function decidePreviewDownload(id: string, action: PreviewDownloadAction): Promise<boolean> {
  return window.hermesDesktop?.previewDownloads?.decide(id, action) ?? Promise.resolve(false)
}

export function revealPreviewDownload(id: string): Promise<boolean> {
  return window.hermesDesktop?.previewDownloads?.reveal(id) ?? Promise.resolve(false)
}

/** Hide a settled card and let Electron forget it. A card still waiting for a decision is
 *  discarded instead of hidden, so nothing is left paused in staging. */
export function dismissPreviewDownload(id: string): void {
  const current = $previewDownloads.get()

  if (current[id]?.state === 'review') {
    void decidePreviewDownload(id, 'discard')
  } else {
    void window.hermesDesktop?.previewDownloads?.forget(id)
  }

  const { [id]: _dismissed, ...rest } = current
  $previewDownloads.set(rest)
}
