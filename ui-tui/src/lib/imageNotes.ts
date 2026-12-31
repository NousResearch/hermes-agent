// The image notes a surface adds to a typed prompt for the model, split back off: the gateway's and the
// CLI's leading vision descriptions (`[The user sent|attached an image…image_url: <path>]`) and
// `build_native_content_parts`' trailing `[Image attached at: <path>]` hints. Mirrors
// agent/image_routing.py::split_image_notes; keep the two in step.
//
// Audio and video clips add their own lines to that trailing block
// (`[Audio|Video attached at: <path> | <duration>]`), a native video turn carries a
// `[Video frames from <path> | …]` part label, and a text-only model gets
// `[The user attached an audio file|a video at: <path>]` notes instead.

import { mediaBasename, type MediaKind } from './mediaAttachments.js'

const IMAGE_NOTE_RE = /^\[The user (?:sent|attached) an image[\s\S]*?image_url: ([^\n]+?)(?: ~)?\](?:\n\n|$)/
const NATIVE_HINTS_RE = /(?:^|\n\n)((?:\[(?:Image|Audio|Video) attached(?: at)?: [^\n]+\]\n?)+)$/
const NATIVE_HINT_RE = /\[Image attached(?: at)?: ([^\n]+)\]/g
const DEFAULT_CAPTIONS = new Set(['What do you see in this image?', "What's in this attachment?"])

// One clip line, whole: a native hint (`| <duration>` after the path) or a text-mode note.
const MEDIA_HINT_LINE_RE = /^\[(Audio|Video) attached at: (.+?)(?: \| [^\n|]*)?\]$/
const MEDIA_NOTE_LINE_RE = /^\[The user attached (?:an (audio) file|a (video)) at: (.+?)\]$/
const VIDEO_FRAMES_LINE_RE = /^\[Video frames from /

export interface MediaNote {
  kind: MediaKind
  path: string
}

const mediaNoteOf = (line: string): MediaNote | null => {
  const hint = MEDIA_HINT_LINE_RE.exec(line)

  if (hint) {
    return { kind: hint[1]!.toLowerCase() as MediaKind, path: hint[2]!.trim() }
  }

  const note = MEDIA_NOTE_LINE_RE.exec(line)

  return note ? { kind: (note[1] ?? note[2]) as MediaKind, path: note[3]!.trim() } : null
}

/** The transcript label for a clip: `[audio: beeps.wav]` / `[video: clip.mp4]`. */
export const mediaLabel = ({ kind, path }: MediaNote) => `[${kind}: ${mediaBasename(path)}]`

/** The clip notes in `text` and the text without them or any `[Video frames from …]` label; the
 *  default caption a clip-only turn got comes back empty. Text without either comes back unchanged. */
export function splitMediaNotes(text: string): { media: MediaNote[]; text: string } {
  const media: MediaNote[] = []
  const lines = text.split('\n')
  const kept: string[] = []

  for (const line of lines) {
    const note = mediaNoteOf(line.trim())

    if (note) {
      media.push(note)
    } else if (!VIDEO_FRAMES_LINE_RE.test(line.trim())) {
      kept.push(line)
    }
  }

  if (kept.length === lines.length) {
    return { media, text }
  }

  const rest = kept.join('\n').trim()

  return { media, text: media.length && DEFAULT_CAPTIONS.has(rest) ? '' : rest }
}

/** A stored user turn as the transcript shows it: clip notes become `[audio|video: <name>]` labels. */
export function labelMediaNotes(text: string): string {
  const { media, text: rest } = splitMediaNotes(text)

  return rest === text ? text : [rest, media.map(mediaLabel).join('\n')].filter(Boolean).join('\n\n')
}

/** What the user typed and the images and clips the notes name; text without notes comes back unchanged. */
export function splitImageNotes(text: string): { images: string[]; media: MediaNote[]; text: string } {
  const images: string[] = []
  let media: MediaNote[] = []
  let rest = text
  let match: null | RegExpExecArray

  while ((match = IMAGE_NOTE_RE.exec(rest))) {
    images.push(match[1]!.trim())
    rest = rest.slice(match[0].length)
  }

  const hints = images.length ? null : NATIVE_HINTS_RE.exec(rest)

  if (hints) {
    images.push(...[...hints[1]!.matchAll(NATIVE_HINT_RE)].map(hit => hit[1]!.trim()))
    media = splitMediaNotes(hints[1]!).media
    rest = splitMediaNotes(rest.slice(0, hints.index)).text
    rest = DEFAULT_CAPTIONS.has(rest.trim()) ? '' : rest
  } else {
    const split = splitMediaNotes(rest)

    media = split.media
    rest = split.text
  }

  return { images, media, text: rest }
}
