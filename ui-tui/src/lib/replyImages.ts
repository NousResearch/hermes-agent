// The local images an assistant reply embeds — `![alt](path "title")` or a whole `MEDIA:<path>`
// line — outside fenced code, in order, deduplicated, at most four. Mirrors
// agent/terminal_image.py::reply_image_paths (the classic CLI's copy); keep the two in step.
// A relative path is taken from `cwd`; `file://` is a local path; remote URLs are skipped. The
// gateway's image.render checks the file exists, so a missing one just draws nothing.

import { homedir } from 'os'
import { isAbsolute, join } from 'path'

const IMAGE_RE = /!\[[^\]\n]*\]\(\s*<?([^\s<>()]+)>?(?:\s+"[^"\n]*")?\s*\)/g
const MEDIA_RE = /^\s*[`"']?MEDIA:\s*(\S+?)[`"']?\s*$/
const FENCE_RE = /^\s*(`{3,}|~{3,})(.*)$/
const RENDERABLE_RE = /\.(?:png|jpe?g|gif|webp|bmp|tiff?|ico)$/i
const LIMIT = 4

export function replyImagePaths(text: string, cwd: string): string[] {
  if (!text.includes('![') && !text.includes('MEDIA:')) {
    return []
  }

  const found: string[] = []
  let fence: null | string = null

  for (const line of text.split(/\r?\n/)) {
    const mark = line.match(FENCE_RE)

    if (mark) {
      if (fence === null) {
        fence = mark[1]!
      } else if (mark[1]![0] === fence[0] && mark[1]!.length >= fence.length && !mark[2]!.trim()) {
        fence = null
      }

      continue
    }

    if (fence !== null) {
      continue
    }

    const media = line.match(MEDIA_RE)?.[1]
    const targets = media ? [media] : [...line.matchAll(IMAGE_RE)].map(m => m[1]!)

    for (const raw of targets) {
      const target = raw.replace(/^file:\/\//, '').replace(/^~(?=$|\/)/, homedir())

      if (target.includes('://') || target.startsWith('data:') || !RENDERABLE_RE.test(target)) {
        continue
      }

      const path = isAbsolute(target) ? target : join(cwd, target)

      if (!found.includes(path)) {
        found.push(path)

        if (found.length === LIMIT) {
          return found
        }
      }
    }
  }

  return found
}
