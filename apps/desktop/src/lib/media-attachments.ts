/**
 * Audio files and videos the composer sends to the model natively (`media.attach`), as their own
 * chip kinds. The extension sets mirror AUDIO_EXTENSIONS / VIDEO_EXTENSIONS in
 * agent/media_input.py: the gateway decides per model whether a clip goes in natively or as a path
 * note, so the composer only has to recognize which files are clips.
 */
const AUDIO_EXTENSIONS = ['wav', 'mp3', 'm4a', 'aac', 'ogg', 'oga', 'opus', 'flac', 'weba', 'aiff', 'aif', 'amr']
const VIDEO_EXTENSIONS = ['mp4', 'mov', 'm4v', 'mkv', 'avi', 'mpeg', 'mpg', '3gp', 'wmv', 'flv', 'webm']

export type MediaAttachmentKind = 'audio' | 'video'

/** Picker filter extensions for the audio/video entry. */
export const MEDIA_PICKER_EXTENSIONS: readonly string[] = [...AUDIO_EXTENSIONS, ...VIDEO_EXTENSIONS]

function extensionOf(path: string): string {
  const name = path.split(/[\\/]/).pop() ?? ''
  const dot = name.lastIndexOf('.')

  return dot > 0 ? name.slice(dot + 1).toLowerCase() : ''
}

/** 'audio' / 'video' for a clip path by extension, else null. */
export function mediaAttachmentKind(path: string): MediaAttachmentKind | null {
  const ext = extensionOf(path)

  return AUDIO_EXTENSIONS.includes(ext) ? 'audio' : VIDEO_EXTENSIONS.includes(ext) ? 'video' : null
}

/** A dropped or pasted File that is a clip, by name first, then by MIME. Never a folder. */
export function droppedMediaKind(file: File, filePath: string, isDirectory?: boolean): MediaAttachmentKind | null {
  if (isDirectory) {
    return null
  }

  const byName = mediaAttachmentKind(file.name) ?? mediaAttachmentKind(filePath)

  if (byName) {
    return byName
  }

  const mime = file.type.toLowerCase()

  return mime.startsWith('audio/') ? 'audio' : mime.startsWith('video/') ? 'video' : null
}

export function isMediaAttachmentKind(kind: string): kind is MediaAttachmentKind {
  return kind === 'audio' || kind === 'video'
}

/** Attachment kinds staged onto the gateway at submit (bytes or path), as opposed to pure refs. */
export function isGatewayStagedKind(kind: string): boolean {
  return kind === 'image' || kind === 'file' || isMediaAttachmentKind(kind)
}

// Hint lines a sent turn's first text part carries for each clip
// (agent/media_input.py build_native_media_parts), the labelled frame group a
// video adds, and the durable-row marker for an audio part. None is prose.
const MEDIA_HINT_LINE_RE = /^\[(Audio|Video) attached at: (.+?)(?: \| [^\]|]*)?\]$/
const VIDEO_FRAMES_LINE_RE = /^\[Video frames from .+\]$/
const AUDIO_OMITTED_LINE_RE = /^\[audio omitted: not kept in saved history\]$/
const SCREENSHOT_LINE_RE = /^\[screenshot(?: detail=\w+)?\]$/

/**
 * Lift a stored user turn's clip hint lines into `@file:` refs (the attachment row renders an
 * audio/video player for them) and drop each video's frame group: the `[Video frames from …]`
 * label, the `[screenshot]` placeholders its frames persisted as, and its soundtrack's omission
 * marker. Text without clip hints comes back unchanged so the image-suffix parser still applies.
 */
export function liftMediaHints(
  text: string,
  formatRef: (path: string) => string
): { refs: string[]; text: string } {
  if (!text.includes(' attached at: ') && !text.includes('[Video frames from ')) {
    return { refs: [], text }
  }

  const refs: string[] = []
  const kept: string[] = []
  let inFrameGroup = false

  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    const hint = MEDIA_HINT_LINE_RE.exec(trimmed)

    if (hint) {
      refs.push(`@file:${formatRef(hint[2])}`)

      continue
    }

    if (VIDEO_FRAMES_LINE_RE.test(trimmed)) {
      inFrameGroup = true

      continue
    }

    if (AUDIO_OMITTED_LINE_RE.test(trimmed)) {
      continue
    }

    if (inFrameGroup && SCREENSHOT_LINE_RE.test(trimmed)) {
      continue
    }

    inFrameGroup = false
    kept.push(line)
  }

  if (!refs.length && kept.length === text.split('\n').length) {
    return { refs: [], text }
  }

  return { refs, text: kept.join('\n').replace(/\n+$/, '') }
}
