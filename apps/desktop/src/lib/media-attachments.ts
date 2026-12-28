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

// Pathless media files have to be buffered in full. Match /api/chat/media-upload (CHAT_MEDIA_MAX_BYTES).
const MEDIA_BUFFER_MAX_BYTES = 64 * 1024 * 1024

const CLIP_MIME_EXTENSIONS = new Map([
  ['audio/aac', 'aac'], ['audio/aiff', 'aiff'], ['audio/amr', 'amr'], ['audio/flac', 'flac'],
  ['audio/m4a', 'm4a'], ['audio/mp3', 'mp3'], ['audio/mp4', 'm4a'], ['audio/mpeg', 'mp3'],
  ['audio/ogg', 'ogg'], ['audio/opus', 'opus'], ['audio/vnd.wave', 'wav'], ['audio/wav', 'wav'],
  ['audio/wave', 'wav'], ['audio/webm', 'weba'], ['audio/x-aac', 'aac'], ['audio/x-aiff', 'aiff'],
  ['audio/x-flac', 'flac'], ['audio/x-m4a', 'm4a'], ['audio/x-mpeg', 'mp3'], ['audio/x-pn-wav', 'wav'],
  ['audio/x-wav', 'wav'],
  ['video/3gpp', '3gp'], ['video/avi', 'avi'], ['video/mp4', 'mp4'], ['video/mpeg', 'mpeg'],
  ['video/msvideo', 'avi'], ['video/quicktime', 'mov'], ['video/webm', 'webm'], ['video/x-flv', 'flv'],
  ['video/x-m4v', 'm4v'], ['video/x-matroska', 'mkv'], ['video/x-ms-wmv', 'wmv'], ['video/x-msvideo', 'avi']
])

export function checkMediaBufferSize(file: File, kind: 'clip' | 'file'): void {
  if (!file.size) {
    throw new Error(`The ${kind} is empty.`)
  }

  if (file.size > MEDIA_BUFFER_MAX_BYTES) {
    throw new Error(`The ${kind} exceeds the ${MEDIA_BUFFER_MAX_BYTES / (1024 * 1024)} MiB attachment limit.`)
  }
}

export function midiFileExtension(file: File): string | null {
  const ext = extensionOf(file.name)

  return ext === 'mid' || ext === 'midi' ? `.${ext}` : null
}

/** Both the gateway and Desktop need a real clip extension, even for a nameless clipboard File. */
export function bufferedClip(file: File): { extension: string; filename: string } {
  checkMediaBufferSize(file, 'clip')

  if (mediaAttachmentKind(file.name)) {
    return { extension: `.${extensionOf(file.name)}`, filename: file.name }
  }

  const ext = CLIP_MIME_EXTENSIONS.get(file.type.split(';')[0]!.trim().toLowerCase())

  if (!ext) {
    throw new Error('Unsupported audio or video type')
  }

  return { extension: `.${ext}`, filename: `${file.name || 'clip'}.${ext}` }
}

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

/** Native clips need a supported path extension. Buffered clips can derive one from MIME. */
export function droppedMediaKind(file: File, filePath: string, isDirectory?: boolean): MediaAttachmentKind | null {
  if (isDirectory) {
    return null
  }

  if (filePath) {
    return mediaAttachmentKind(filePath)
  }

  const byName = mediaAttachmentKind(file.name)

  if (byName) {
    return byName
  }

  const baseMime = file.type.split(';')[0]!.trim().toLowerCase()
  const extByMime = CLIP_MIME_EXTENSIONS.get(baseMime)

  if (!extByMime) {
    return null
  }

  return AUDIO_EXTENSIONS.includes(extByMime) ? 'audio' : 'video'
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
// Text-mode path notes the model got instead of the clip: the CLI/TUI's, and the session owner's
// inbound note (gateway/run_inbound.py::_prepend_inbound_media_file_notes). Never bubble prose.
const MEDIA_NOTE_LINE_RE = /^\[The user attached (?:an audio file|a video) at: (.+)\]$/
const INBOUND_MEDIA_NOTE_LINE_RE =
  /^\[The user sent (?:an audio file|a video) attachment: '.*?'\. It is saved at: (.+?)\. Its content is not inlined here\..*\]$/

/** The clip path a hint or text-mode note line names, else null. */
function clipPathOf(line: string): null | string {
  return (MEDIA_HINT_LINE_RE.exec(line)?.[2] ?? MEDIA_NOTE_LINE_RE.exec(line)?.[1] ?? INBOUND_MEDIA_NOTE_LINE_RE.exec(line)?.[1]) || null
}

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
  if (!/ attached at: |\[Video frames from |\[The user (?:attached|sent) (?:an audio|a video)/.test(text)) {
    return { refs: [], text }
  }

  const refs: string[] = []
  const kept: string[] = []
  let inFrameGroup = false

  for (const line of text.split('\n')) {
    const trimmed = line.trim()
    const clipPath = clipPathOf(trimmed)

    if (clipPath) {
      refs.push(`@file:${formatRef(clipPath.trim())}`)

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

  const rest = kept.join('\n').trim()

  // A clip-only turn's default caption is the gateway's, not something the user typed.
  return { refs, text: refs.length && rest === "What's in this attachment?" ? '' : rest }
}
