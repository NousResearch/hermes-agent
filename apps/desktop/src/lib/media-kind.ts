// A leaf on purpose: `lib/media` imports `preview-file-target`, which needs this table too.

export type MediaKind = 'audio' | 'image' | 'video' | 'file'

interface MediaInfo {
  kind: MediaKind
  mime: string
}

export const MEDIA_BY_EXT: Record<string, MediaInfo> = {
  avi: { kind: 'video', mime: 'video/x-msvideo' },
  bmp: { kind: 'image', mime: 'image/bmp' },
  flac: { kind: 'audio', mime: 'audio/flac' },
  gif: { kind: 'image', mime: 'image/gif' },
  jpeg: { kind: 'image', mime: 'image/jpeg' },
  jpg: { kind: 'image', mime: 'image/jpeg' },
  m4a: { kind: 'audio', mime: 'audio/mp4' },
  mkv: { kind: 'video', mime: 'video/x-matroska' },
  mov: { kind: 'video', mime: 'video/quicktime' },
  mp3: { kind: 'audio', mime: 'audio/mpeg' },
  mp4: { kind: 'video', mime: 'video/mp4' },
  ogg: { kind: 'audio', mime: 'audio/ogg' },
  opus: { kind: 'audio', mime: 'audio/ogg; codecs=opus' },
  png: { kind: 'image', mime: 'image/png' },
  svg: { kind: 'image', mime: 'image/svg+xml' },
  wav: { kind: 'audio', mime: 'audio/wav' },
  webm: { kind: 'video', mime: 'video/webm' },
  webp: { kind: 'image', mime: 'image/webp' }
}

// A native path may contain a literal `#` or `?` (`C:\Music\track #07.mp3`).
// Cutting the path there drops the extension, so a playable file is typed as
// a plain file. A real URL still loses its query and fragment first.
export function pathExtension(path: string, known: (ext: string) => boolean): string | undefined {
  const extOf = (value: string): string | undefined => {
    const base = value.split(/[\\/]/).pop() ?? ''
    const dot = base.lastIndexOf('.')

    if (dot <= 0 || dot === base.length - 1) {
      return undefined
    }

    return base.slice(dot + 1).toLowerCase()
  }

  const isUrl = /^[a-z][a-z0-9+.-]*:/i.test(path) && !/^[a-z]:[\\/]/i.test(path)

  if (isUrl) {
    return extOf(path.split(/[?#]/, 1)[0] ?? '')
  }

  const literal = extOf(path)

  if (literal && known(literal)) {
    return literal
  }

  return extOf(path.split(/[?#]/, 1)[0] ?? '')
}

export function mediaInfo(path: string): MediaInfo | undefined {
  const ext = pathExtension(path, value => Object.prototype.hasOwnProperty.call(MEDIA_BY_EXT, value))

  return ext ? MEDIA_BY_EXT[ext] : undefined
}

export function mediaKind(path: string): MediaKind {
  return mediaInfo(path)?.kind ?? 'file'
}

/**
 * Is this path playable as AUDIO?
 *
 * Deliberately derived from the same table `mediaKind()` reads: the preview
 * rail refusing a `.wav` the chat transcript can play (or playing a video
 * container in the audio branch) is the bug class this predicate exists to
 * prevent. Video answers `false` — it shares the media pipeline but not the
 * player affordances.
 */
export function isAudioFilePath(path: string): boolean {
  return mediaKind(path) === 'audio'
}

/** Is this path playable as VIDEO? Same table, for the rail's video player. */
export function isVideoFilePath(path: string): boolean {
  return mediaKind(path) === 'video'
}
