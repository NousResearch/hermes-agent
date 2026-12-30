import { Zip, ZipPassThrough } from 'fflate'

import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { downloadBlob } from '@/lib/download'
import { gatewayImageProxyDataUrl, isArtifactFilePath, mediaName, resolveMediaDisplaySrc } from '@/lib/media'
import { notify } from '@/store/notifications'

import { downloadItem, itemOwner } from './library-actions'
import type { LibraryPick } from './library-attach'
import { librarySelectionCopy } from './library-selection-copy'

/** The archive is built in memory: items past this total are left out and named. */
const ZIP_MAX_BYTES = 512 * 1024 * 1024

function bytesOfDataUrl(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',')

  if (!dataUrl.startsWith('data:') || comma < 0) {
    throw new Error('No file data')
  }

  const body = dataUrl.slice(comma + 1)

  return /;base64$/i.test(dataUrl.slice(0, comma))
    ? Uint8Array.from(atob(body), char => char.charCodeAt(0))
    : new TextEncoder().encode(decodeURIComponent(body))
}

/** The item's bytes through the reads its preview already uses, pinned to the owner of its chat. */
async function readPick({ chat, item }: LibraryPick): Promise<Uint8Array> {
  const owner = { connectionId: itemOwner(chat)?.connectionId, profile: chat?.profile ?? item.profile }

  if (isArtifactFilePath(item.value)) {
    return bytesOfDataUrl(await resolveMediaDisplaySrc(item.value, owner, item.sessionId, 'open', true))
  }

  return bytesOfDataUrl(item.value.startsWith('data:') ? item.value : await gatewayImageProxyDataUrl(item.href, owner))
}

/** A flat entry name no archiver can place outside its folder, numbered when chats share one. */
function entryName(pick: LibraryPick, taken: Set<string>): string {
  const source = pick.item.value.startsWith('data:') ? pick.item.label : mediaName(pick.item.value)
  // eslint-disable-next-line no-control-regex -- control characters are what is being removed
  const name = source.replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_').replace(/^\.+$/, '_') || 'file'
  const dot = name.lastIndexOf('.')
  const [stem, ext] = dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, '']
  let unique = name

  for (let n = 2; taken.has(unique.toLowerCase()); n += 1) {
    unique = `${stem} (${n})${ext}`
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
      const bytes = await readPick(pick)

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
    notify({ kind: 'error', message: copy.zipEmpty })

    return
  }

  zip.end()
  downloadBlob(new Blob(chunks, { type: 'application/zip' }), `library-${localDay(new Date())}.zip`)
  notify(
    leftOut.length > 0
      ? { kind: 'warning', message: copy.zipLeftOut(leftOut.join(', ')) }
      : { kind: 'info', message: copy.zipReady(taken.size) }
  )
}
