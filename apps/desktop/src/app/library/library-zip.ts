import { Zip, ZipPassThrough } from 'fflate'

import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { downloadBlob } from '@/lib/download'
import { mediaName } from '@/lib/media'
import { notify } from '@/store/notifications'

import { downloadItem } from './library-actions'
import type { LibraryPick } from './library-attach'
import { libraryItemBytes } from './library-bytes'
import { librarySelectionCopy } from './library-selection-copy'

/** The archive is built in memory: items past this total are left out and named. */
const ZIP_MAX_BYTES = 512 * 1024 * 1024

const INLINE_EXTENSIONS: Record<string, string> = {
  'image/avif': 'avif',
  'image/bmp': 'bmp',
  'image/gif': 'gif',
  'image/heic': 'heic',
  'image/jpeg': 'jpg',
  'image/png': 'png',
  'image/svg+xml': 'svg',
  'image/tiff': 'tiff',
  'image/vnd.microsoft.icon': 'ico',
  'image/webp': 'webp',
  'image/x-icon': 'ico'
}

/** ZIP entry names are bytes in a 16-bit length field, and most extractors cap one name at 255
 *  bytes; an inline data URL's base64 body or a deep path overflows that and fails extraction. */
const ENTRY_NAME_MAX_BYTES = 180

const utf8Length = (text: string) => new TextEncoder().encode(text).length

function truncateUtf8(text: string, maxBytes: number): string {
  if (utf8Length(text) <= maxBytes) {
    return text
  }

  let out = ''
  let used = 0

  for (const char of text) {
    const size = utf8Length(char)

    if (used + size > maxBytes) {
      break
    }

    out += char
    used += size
  }

  return out
}

/** Inline bytes have no path: the index labels a data URL by its own base64 body, which is not a
 *  name. Keep a real short label and its type's extension, else name it `image.<ext>`. */
function inlineEntrySource(value: string, label: string): string {
  const mime = /^data:([^;,]+)/i.exec(value)?.[1]?.trim().toLowerCase() ?? ''
  const ext = INLINE_EXTENSIONS[mime]
  const name = label.trim()
  const usable =
    name.length > 0 &&
    name.length <= 80 &&
    !name.startsWith('data:') &&
    !name.includes(';base64,') &&
    !name.includes(',') &&
    !name.includes('/')

  if (!usable) {
    return `${mime.startsWith('image/') ? 'image' : 'file'}.${ext ?? 'bin'}`
  }

  if (!ext) {
    return name
  }

  const dot = name.lastIndexOf('.')

  return `${dot > 0 ? name.slice(0, dot) : name}.${ext}`
}

/** A flat entry name no archiver can place outside its folder, kept under the byte cap and
 *  numbered when chats share one. */
function entryName(pick: LibraryPick, taken: Set<string>): string {
  const source = pick.item.value.startsWith('data:')
    ? inlineEntrySource(pick.item.value, pick.item.label)
    : mediaName(pick.item.value)
  // eslint-disable-next-line no-control-regex -- control characters are what is being removed
  const name = source.replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_').replace(/^\.+$/, '_') || 'file'
  const dot = name.lastIndexOf('.')
  const [stem, ext] =
    dot > 0
      ? [
          truncateUtf8(name.slice(0, dot), ENTRY_NAME_MAX_BYTES - 16),
          truncateUtf8(name.slice(dot), 16)
        ]
      : [truncateUtf8(name, ENTRY_NAME_MAX_BYTES - 16), '']
  let unique = `${stem}${ext}`

  for (let n = 2; taken.has(unique.toLowerCase()); n += 1) {
    const suffix = ` (${n})`
    const room = ENTRY_NAME_MAX_BYTES - utf8Length(suffix) - utf8Length(ext)

    unique = `${truncateUtf8(stem, room)}${suffix}${ext}`
  }

  taken.add(unique.toLowerCase())

  return unique
}

const localDay = (now: Date) =>
  [now.getFullYear(), now.getMonth() + 1, now.getDate()].map(part => String(part).padStart(2, '0')).join('-')

/** Save the picks: one as itself, several as one ZIP. An item that cannot be read (gone, over the
 *  preview read's size cap) is left out and named, never silently missing. */
export async function downloadLibraryPicks(
  picks: readonly LibraryPick[],
  onProgress: (done: number) => void
): Promise<void> {
  const only = picks.length === 1 ? picks[0] : undefined

  if (only) {
    await downloadItem(only.item, only.chat)

    return
  }

  const copy = librarySelectionCopy(getRuntimeI18nLocale())
  const chunks: Uint8Array<ArrayBuffer>[] = []
  const leftOut: string[] = []
  const taken = new Set<string>()
  let total = 0

  const zip = new Zip((error, chunk) => {
    if (error) {
      throw error
    }

    chunks.push(chunk as Uint8Array<ArrayBuffer>)
  })

  // One at a time: a selection can span big files, and each is held as text and as bytes.
  for (const [index, pick] of picks.entries()) {
    try {
      const bytes = (await libraryItemBytes(pick)).bytes

      if (total + bytes.length > ZIP_MAX_BYTES) {
        throw new Error('ZIP is full')
      }

      total += bytes.length
      const entry = new ZipPassThrough(entryName(pick, taken))
      zip.add(entry)
      entry.push(bytes, true)
    } catch {
      leftOut.push(pick.item.label)
    }

    onProgress(index + 1)
  }

  if (taken.size === 0) {
    notify({ kind: 'error', durationMs: 0, message: copy.zipEmpty })

    return
  }

  zip.end()
  downloadBlob(new Blob(chunks, { type: 'application/zip' }), `library-${localDay(new Date())}.zip`)
  notify(
    leftOut.length > 0
      ? { kind: 'warning', durationMs: 0, message: copy.zipLeftOut(leftOut.join(', ')) }
      : { kind: 'info', message: copy.zipReady(taken.size) }
  )
}
