import { randomUUID } from 'node:crypto'
import { open, readFile } from 'node:fs/promises'
import { basename, extname, join } from 'node:path'

import type { SubmissionDestination } from '../app/submissionDestination.js'
import { sessionCwd } from '../app/uiStore.js'
import type { GatewayClient } from '../gatewayClient.js'
import { t } from '../i18n/runtime.js'

import { resolveImagePath } from './imageAttachments.js'
import { mkdirUnderHome } from './profileHome.js'

// Audio files and videos ride the composer's image affordances (path paste, drag-drop, /image) but
// go to the gateway's `media.attach`, which queues them for the next turn. The extension lists
// mirror the gateway's; it answers 4016 for anything else, and the caller falls back.

export type MediaKind = 'audio' | 'video'

/** `media.attach`'s reply (AttachedMediaResult in the gateway contract). */
export interface AttachedMediaResult {
  attached: boolean
  bytes?: null | number
  count?: null | number
  kind?: MediaKind | null
  mime?: null | string
  message?: null | string
  name?: null | string
  path?: null | string
  remainder?: null | string
  text?: null | string
}

const AUDIO_EXT = new Set(['aac', 'aif', 'aiff', 'amr', 'flac', 'm4a', 'mp3', 'oga', 'ogg', 'opus', 'wav', 'weba'])
const VIDEO_EXT = new Set(['3gp', 'avi', 'flv', 'm4v', 'mkv', 'mov', 'mp4', 'mpeg', 'mpg', 'webm', 'wmv'])

// The first `.ext` that ends a word: the dropped path's own, before any caption typed after it.
const FIRST_EXT_RE = /\.([A-Za-z0-9]+)(?=["']?(?:\s|$))/

/** Audio or video when a dropped path (quoted or not, maybe followed by text) names such a file. */
export function mediaKindOfDrop(raw: string): MediaKind | null {
  const ext = FIRST_EXT_RE.exec(raw.trim())?.[1]?.toLowerCase()

  return !ext ? null : AUDIO_EXT.has(ext) ? 'audio' : VIDEO_EXT.has(ext) ? 'video' : null
}

/** The file name a label shows: the last segment of a POSIX or Windows path. */
export const mediaBasename = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? path

// The owner's 64 MiB decoded cap (tui_gateway.prompt_attachments._MEDIA_ATTACH_BYTES_MAX_BYTES).
const MAX_MEDIA_BYTES = 64 * 1024 * 1024

const MEDIA_MIME: Record<string, string> = {
  '3gp': 'video/3gpp',
  aac: 'audio/aac',
  aif: 'audio/aiff',
  aiff: 'audio/aiff',
  amr: 'audio/amr',
  avi: 'video/x-msvideo',
  flac: 'audio/flac',
  flv: 'video/x-flv',
  m4a: 'audio/mp4',
  m4v: 'video/mp4',
  mkv: 'video/x-matroska',
  mov: 'video/quicktime',
  mp3: 'audio/mpeg',
  mp4: 'video/mp4',
  mpeg: 'video/mpeg',
  mpg: 'video/mpeg',
  oga: 'audio/ogg',
  ogg: 'audio/ogg',
  opus: 'audio/opus',
  wav: 'audio/wav',
  weba: 'audio/webm',
  webm: 'video/webm',
  wmv: 'video/x-ms-wmv'
}

/**
 * Session-authority twin of `stageImagePath` for an audio file or video: the ORIGINAL file is staged
 * (the owner's native-media route builds frames + soundtrack from it) and its `{path, mime}` rides
 * prompt.submit `attachments`. Local: copied into `<profileHome>/cache/images`; remote: `media.attach_bytes`.
 */
export async function stageMediaPath(
  raw: string,
  gw: GatewayClient,
  destination: SubmissionDestination
): Promise<AttachedMediaResult & { mime: string; path: string }> {
  const remote = Boolean(process.env.HERMES_TUI_GATEWAY_URL?.trim())
  const base = (remote ? process.env.HERMES_CWD : sessionCwd()) || process.cwd()
  const source = await resolveImagePath(raw, base, MAX_MEDIA_BYTES)
  const ext = extname(source.path).slice(1).toLowerCase()
  const kind = mediaKindOfDrop(source.path)
  const mime = MEDIA_MIME[ext]

  if (!kind || !mime) {
    throw new Error(t('canonical.images.unsupported'))
  }
  const bytes = await readFile(source.path)
  const name = basename(source.path)
  const reply = { attached: true, kind, name, remainder: source.remainder }

  if (remote) {
    const result = await gw.request<{ kind?: MediaKind | null; mime?: string; path?: string }>('media.attach_bytes', {
      session_id: destination.sid,
      filename: `${randomUUID()}.${ext}`,
      content_base64: bytes.toString('base64')
    })

    if (!result?.path) {
      throw new Error(t('canonical.images.noOwnerPath'))
    }

    // The owner settles an ambiguous container (.mp4/.webm…) by its streams: an audio-only one is audio.
    const owned = result.kind === 'audio' || result.kind === 'video' ? result.kind : kind
    const ownedMime = result.mime || (owned === kind ? mime : mime.replace(/^\w+\//, `${owned}/`))

    return { ...reply, kind: owned, path: result.path, mime: ownedMime }
  }

  const directory = join(destination.profileHome, 'cache', 'images')
  mkdirUnderHome(directory, destination.profileHome, 0o700)
  const path = join(directory, `${randomUUID()}.${ext}`)
  const file = await open(path, 'wx', 0o600)

  try {
    await file.writeFile(bytes)
    await file.sync()
  } finally {
    await file.close()
  }

  return { ...reply, path, mime }
}
