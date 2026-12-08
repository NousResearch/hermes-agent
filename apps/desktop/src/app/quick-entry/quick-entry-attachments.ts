import type { QuickEntryAttachment } from '@/store/quick-entry'

/**
 * Paste / drop → Quick Entry attachments.
 *
 * The quick window has no gateway, so it cannot stage bytes itself. It turns
 * every pasted or dropped item into a LOCAL PATH and lets the primary renderer
 * stage that path exactly like a composer chip:
 *
 * - a file or folder the OS handed over keeps its own path;
 * - image bytes (a screenshot on the clipboard, a dragged image) are persisted
 *   into Desktop's composer-image cache first, the same thing the main
 *   composer's drop does, because Finder can expose a screenshot through a
 *   short-lived temporary path that is gone by the time the prompt is sent.
 *
 * Anything that yields no usable path is reported back by name so the window
 * can say what it could not attach instead of dropping it silently.
 */

/** The slice of `window.hermesDesktop` this needs (injected for testing). */
export interface QuickEntryFileBridge {
  getPathForFile?: (file: File) => string
  saveImageBuffer?: (data: Uint8Array, ext: string, name?: string) => Promise<string>
}

export interface CollectedAttachments {
  attachments: QuickEntryAttachment[]
  /** Display names of items that could not be attached. */
  rejected: string[]
}

// Formats the agent's image path accepts. Other images (HEIC, SVG, …) still
// attach, as files.
const IMAGE_MIME = /^image\/(?:png|jpeg|gif|webp|bmp|tiff)$/i
const IMAGE_EXTENSION = /\.(?:png|jpe?g|gif|webp|bmp|tiff?)$/i

const MIME_EXTENSION: Record<string, string> = {
  'image/bmp': '.bmp',
  'image/gif': '.gif',
  'image/jpeg': '.jpg',
  'image/png': '.png',
  'image/tiff': '.tiff',
  'image/webp': '.webp'
}

function baseName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() || path
}

function isSendableImage(file: File, path: string): boolean {
  return IMAGE_MIME.test(file.type) || IMAGE_EXTENSION.test(path || file.name)
}

function imageExtension(file: File): string {
  const fromName = /\.[a-z0-9]+$/i.exec(file.name)?.[0]

  return fromName?.toLowerCase() || MIME_EXTENSION[file.type.toLowerCase()] || '.png'
}

interface TransferEntry {
  file: File
  isDirectory: boolean
}

function transferEntries(transfer: DataTransfer): TransferEntry[] {
  const items = Array.from(transfer.items ?? []).filter(item => item.kind === 'file')

  if (items.length === 0) {
    return Array.from(transfer.files ?? []).map(file => ({ file, isDirectory: false }))
  }

  const entries: TransferEntry[] = []

  for (const item of items) {
    const file = item.getAsFile()

    if (file) {
      // Read the directory flag now: DataTransfer items go stale after the
      // event handler returns.
      entries.push({ file, isDirectory: Boolean(item.webkitGetAsEntry?.()?.isDirectory) })
    }
  }

  return entries
}

/** True when the transfer carries files rather than only text. */
export function transferHasFiles(transfer: DataTransfer | null | undefined): boolean {
  if (!transfer) {
    return false
  }

  return Array.from(transfer.items ?? []).some(item => item.kind === 'file') || (transfer.files?.length ?? 0) > 0
}

/**
 * Snapshot the transfer synchronously (it is only readable during the event),
 * then resolve every entry to a path. Returns a promise for the async part.
 */
export function collectQuickEntryAttachments(
  transfer: DataTransfer,
  bridge: QuickEntryFileBridge | undefined
): Promise<CollectedAttachments> {
  const entries = transferEntries(transfer)

  return (async () => {
    const attachments: QuickEntryAttachment[] = []
    const rejected: string[] = []

    for (const { file, isDirectory } of entries) {
      let path = ''

      try {
        path = bridge?.getPathForFile?.(file) || ''
      } catch {
        path = ''
      }

      const label = file.name || (path ? baseName(path) : 'Pasted image')

      if (isDirectory) {
        if (path) {
          attachments.push({ kind: 'folder', label, path })
        } else {
          rejected.push(label)
        }

        continue
      }

      if (isSendableImage(file, path)) {
        let saved = ''

        try {
          if (file.size > 0 && bridge?.saveImageBuffer) {
            saved = await bridge.saveImageBuffer(
              new Uint8Array(await file.arrayBuffer()),
              imageExtension(file),
              file.name || undefined
            )
          }
        } catch {
          saved = ''
        }

        const imagePath = saved || path

        if (imagePath) {
          attachments.push({ kind: 'image', label, path: imagePath })
        } else {
          rejected.push(label)
        }

        continue
      }

      if (path) {
        attachments.push({ kind: 'file', label, path })
      } else {
        rejected.push(label)
      }
    }

    return { attachments, rejected }
  })()
}
