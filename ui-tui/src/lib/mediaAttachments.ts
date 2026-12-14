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
