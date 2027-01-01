import { DesktopFileMissingError, isReadFileErrorResult, readDesktopFileText } from '@/lib/desktop-fs'
import {
  deferNetworkPreview,
  filePathFromMediaPath,
  isArtifactFilePath,
  isMarkdownDocumentPath
} from '@/lib/media'
import { LANGUAGE_BY_EXT } from '@/lib/preview-file-target'
import type { IndexedChat } from '@/store/library-items'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { chatOfItem, filePathHere, itemOrigin, readItemFile } from './library-actions'

/** One search reads at most this many files, newest first... */
export const MAX_FILES = 200
/** ...and stops starting new reads once it holds this much text (a file read is itself capped at 8 MB). */
export const MAX_CHARS = 64 * 1024 * 1024
const CONCURRENCY = 4
const EXCERPT_BEFORE = 60
const EXCERPT_AFTER = 140

const PLAIN_TEXT_EXT_RE = /\.(?:txt|text|log|csv|tsv|rst|adoc|org|tex|srt|vtt)$/i

export interface TextExcerpt {
  before: string
  match: string
  after: string
}

export interface TextHit {
  item: ArtifactRecord
  excerpt: TextExcerpt
  /** The machine the file was read from: a hit outlives the item record a refresh replaces. */
  machine: string
  /** The profile on that machine: two of them can hold the same copied chat. */
  profile: string
}

/** Why a file's text was not (fully) searched. */
export type TextProblemReason = 'network' | 'partial' | 'unreadable'

export interface TextProblem {
  item: ArtifactRecord
  reason: TextProblemReason
}

export interface TextScanProgress {
  /** Files read so far, readable or not. */
  done: number
  hits: TextHit[]
  problems: TextProblem[]
}

/** A file on this list's own disks whose name says it holds text; never a web address. */
export function isTextFileItem(item: ArtifactRecord): boolean {
  if (item.kind === 'image' || item.kind === 'video' || !isArtifactFilePath(item.value)) {
    return false
  }

  const ext = /\.[a-z0-9]+$/i.exec(item.value)?.[0].toLowerCase() ?? ''

  return isMarkdownDocumentPath(item.value) || PLAIN_TEXT_EXT_RE.test(ext) || Object.hasOwn(LANGUAGE_BY_EXT, ext)
}

const escapeRegExp = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/** The typed phrase as a pattern: any case, and a line break in the file counts as a space. */
export const phrasePattern = (phrase: string) =>
  new RegExp(phrase.trim().split(/\s+/).map(escapeRegExp).join('\\s+'), 'iu')

// A cut can land inside an emoji; drop the half that is left.
const tidy = (value: string) => value.replace(/^[\uDC00-\uDFFF]|[\uD800-\uDBFF]$/g, '').replace(/\s+/g, ' ')

/** The first place `pattern` occurs, with some text either side; null when it does not. */
export function findExcerpt(text: string, pattern: RegExp): null | TextExcerpt {
  const found = pattern.exec(text)

  if (!found) {
    return null
  }

  const end = found.index + found[0].length
  const start = Math.max(0, found.index - EXCERPT_BEFORE)
  const stop = Math.min(text.length, end + EXCERPT_AFTER)

  return {
    before: (start > 0 ? '…' : '') + tidy(text.slice(start, found.index)).replace(/^ /, ''),
    match: tidy(found[0]),
    after: tidy(text.slice(end, stop)).trimEnd() + (stop < text.length ? '…' : '')
  }
}

type FileOutcome = { chars: number; excerpt?: TextExcerpt; reason?: TextProblemReason }

/** This computer's answer to a read, with the absence its preview reader expects. */
async function readHere(path: string) {
  const result = await window.hermesDesktop.readFileText(path, { automatic: true })

  if (isReadFileErrorResult(result)) {
    throw new DesktopFileMissingError(result)
  }

  return result
}

/** The text of the file, read as its preview reads it: on this machine when the copy is here, else
 * through the machine and chat it belongs to, and again at a sandbox file's own path on this disk. */
export async function readItemText(item: ArtifactRecord, chat: IndexedChat | undefined) {
  const path = filePathFromMediaPath(item.value)
  const here = await filePathHere(path, itemOrigin(item, chat))
  // `itemOwner` drops the `local` id its save bridge has no use for; a read needs it, or a window
  // connected to another machine would send this chat's own files there.
  const owner = chat
    ? { connectionId: chat.connectionId, profile: chat.profile || undefined }
    : { profile: item.profile }
  const scope = { owner, sessionId: item.sessionId }

  return here
    ? readItemFile(here, scope, readHere)
    : readItemFile(path, scope, (readPath, readScope) =>
        readDesktopFileText(readPath, readScope, { automatic: true })
      )
}

async function searchFile(item: ArtifactRecord, chat: IndexedChat | undefined, pattern: RegExp): Promise<FileOutcome> {
  // The user pressed one button, not each file: a share could send their sign-in to another computer.
  if (deferNetworkPreview(item.value)) {
    return { chars: 0, reason: 'network' }
  }

  try {
    const file = await readItemText(item, chat)

    if (file.binary) {
      return { chars: 0, reason: 'unreadable' }
    }

    const text = file.text ?? ''

    // Both facts stand on their own: a cut-short file keeps its match and its partial read.
    return {
      chars: text.length,
      excerpt: findExcerpt(text, pattern) ?? undefined,
      reason: file.truncated ? 'partial' : undefined
    }
  } catch {
    return { chars: 0, reason: 'unreadable' }
  }
}

interface ScanOptions {
  chats: Record<string, IndexedChat>
  files: readonly ArtifactRecord[]
  phrase: string
  signal: AbortSignal
  onProgress: (progress: TextScanProgress) => void
}

/** Look for `phrase` inside `files`, a few at a time, each through the machine and agent that own
 *  it. Only excerpts are kept. After an abort nothing more is read or reported. */
export async function scanTextFiles({ chats, files, onProgress, phrase, signal }: ScanOptions): Promise<void> {
  const pattern = phrasePattern(phrase)
  const queue = files.slice(0, MAX_FILES)
  const outcomes = new Map<number, FileOutcome>()
  let next = 0
  let chars = 0

  const report = () => {
    const progress: TextScanProgress = { done: outcomes.size, hits: [], problems: [] }

    // Newest first, whichever read finished first.
    queue.forEach((item, index) => {
      const outcome = outcomes.get(index)

      if (outcome?.excerpt) {
        const chat = chatOfItem(chats, item)

        progress.hits.push({
          excerpt: outcome.excerpt,
          item,
          machine: chat?.connectionId ?? '',
          profile: chat?.profile ?? item.profile ?? ''
        })
      }

      // Not a fallback for a miss: what a file found and what it could not read are both reported.
      if (outcome?.reason) {
        progress.problems.push({ item, reason: outcome.reason })
      }
    })
    onProgress(progress)
  }

  const worker = async () => {
    while (!signal.aborted && next < queue.length && chars < MAX_CHARS) {
      const index = next++
      const item = queue[index]
      const outcome = await searchFile(item, chatOfItem(chats, item), pattern)

      if (signal.aborted) {
        return
      }

      chars += outcome.chars
      outcomes.set(index, outcome)
      report()
    }
  }

  await Promise.all(Array.from({ length: CONCURRENCY }, worker))
}
