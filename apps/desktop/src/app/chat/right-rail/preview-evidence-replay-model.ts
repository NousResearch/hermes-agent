/**
 * EVIDENCE REPLAY MODEL: what the evidence replay shows beside its frames.
 *
 * - The workspace the recording was tested against (folder, HEAD, the
 *   uncommitted file list) is captured when recording starts, so the replay
 *   can say when the workspace has moved since.
 * - The patch is read from the local git bridge for THAT folder only, with a
 *   bounded number of files, lines and characters. Reads only; nothing here
 *   sends, uploads or saves anything.
 * - Frame omission is the user's explicit per-frame choice; the replay hides
 *   omitted frames and lists where they were.
 */

import type { HermesReviewFile, HermesReviewScope } from '@/global'

export const EVIDENCE_PATCH_LIMITS = {
  maxChars: 200_000,
  maxFileLines: 400,
  maxFiles: 12
} as const

export type EvidencePatchLimits = { [K in keyof typeof EVIDENCE_PATCH_LIMITS]: number }

/** The local git surface the replay reads (a subset of `window.hermesDesktop.git`). */
export interface EvidenceGitReader {
  fileDiff?: (repoPath: string, filePath: string) => Promise<string>
  review?: {
    diff: (repoPath: string, filePath: string, scope: HermesReviewScope) => Promise<string>
    list: (repoPath: string, scope: HermesReviewScope) => Promise<{ files: HermesReviewFile[] }>
    revParse: (repoPath: string, ref?: null | string) => Promise<null | string>
  }
}

export interface EvidenceWorkspace {
  cwd: string
  /** Uncommitted file summary at capture (`path +added -removed status`), sorted. */
  fingerprint: string[]
  /** Only a digest, never the source diff. Null means verification was incomplete. */
  patchDigest?: string | null
  head: string
}

/** Workspace state at the moment recording starts. Null off-repo or without the git bridge. */
export async function captureEvidenceWorkspace(
  git: EvidenceGitReader | null | undefined,
  cwd: string
): Promise<EvidenceWorkspace | null> {
  return git ? ((await readWorkspace(git, cwd, changeReader(git, cwd, 'uncommitted')))?.workspace ?? null) : null
}

type ChangeReader = (path: string) => Promise<string>

/** Reads each file's diff at most once, so every consumer sees the same contents. */
function changeReader(git: EvidenceGitReader, cwd: string, scope: HermesReviewScope): ChangeReader {
  const reads = new Map<string, Promise<string>>()

  return path => {
    let read = reads.get(path)

    if (!read) {
      // Review's default diff is unstaged-only. Use the same HEAD comparison as file preview.
      read = scope === 'uncommitted' && git.fileDiff ? git.fileDiff(cwd, path) : git.review!.diff(cwd, path, scope)
      reads.set(path, read)
    }

    return read
  }
}

async function readWorkspace(git: EvidenceGitReader, cwd: string, read: ChangeReader) {
  const review = git.review

  if (!cwd || !review?.revParse || !review.list) {
    return null
  }

  try {
    const [head, list] = await Promise.all([review.revParse(cwd, 'HEAD'), review.list(cwd, 'uncommitted')])

    if (!head || !list?.files) {
      return null
    }

    const patchDigest = await digestWorkspace(read, list.files)
    const workspace: EvidenceWorkspace = { cwd, fingerprint: fingerprintFiles(list.files), head, patchDigest }

    return { files: list.files, workspace }
  } catch {
    return null
  }
}

async function digestWorkspace(read: ChangeReader, files: HermesReviewFile[]) {
  if (!files.length || files.length > EVIDENCE_PATCH_LIMITS.maxFiles) {
    return null
  }

  try {
    const changes = []
    let remaining = EVIDENCE_PATCH_LIMITS.maxChars

    for (const path of files.map(file => file.path).sort()) {
      const diff = await read(path)

      remaining -= diff.length
      if (!diff || remaining < 0 || diff.includes('Binary files ')) {
        return null
      }
      changes.push([path, diff])
    }

    const bytes = new TextEncoder().encode(JSON.stringify(changes))
    const digest = await crypto.subtle.digest('SHA-256', bytes)

    return Array.from(new Uint8Array(digest)).join('.')
  } catch {
    return null
  }
}

export function fingerprintFiles(files: readonly HermesReviewFile[]): string[] {
  return files.map(file => `${file.path} +${file.added} -${file.removed} ${file.status}`).sort()
}

/** The label the recorder stores as its revision (short HEAD + uncommitted count). */
export function workspaceRevisionLabel(workspace: EvidenceWorkspace): string {
  const short = workspace.head.slice(0, 12)
  const changed = workspace.fingerprint.length

  return changed > 0 ? `${short} +${changed} uncommitted` : short
}

export type EvidenceDrift =
  | { kind: 'head'; now: string; recorded: string }
  | { kind: 'uncommitted'; now: number; recorded: number }
  | { kind: 'unknown' }

/** Why the workspace no longer matches the recording, or null when it does. */
export function workspaceDrift(recorded: EvidenceWorkspace, current: EvidenceWorkspace | null): EvidenceDrift | null {
  if (!current) {
    return { kind: 'unknown' }
  }

  if (current.head !== recorded.head) {
    return { kind: 'head', now: current.head.slice(0, 12), recorded: recorded.head.slice(0, 12) }
  }

  const same =
    current.fingerprint.length === recorded.fingerprint.length &&
    current.fingerprint.every((entry, index) => entry === recorded.fingerprint[index])

  if (same && recorded.fingerprint.length && recorded.patchDigest !== undefined) {
    if (!recorded.patchDigest || !current.patchDigest) {
      return { kind: 'unknown' }
    }
    if (recorded.patchDigest !== current.patchDigest) {
      return { kind: 'uncommitted', now: current.fingerprint.length, recorded: recorded.fingerprint.length }
    }
  }

  return same ? null : { kind: 'uncommitted', now: current.fingerprint.length, recorded: recorded.fingerprint.length }
}

/** The patch under test: uncommitted work when there was any at capture, else the branch. */
export function evidencePatchScope(workspace: EvidenceWorkspace): HermesReviewScope {
  return workspace.fingerprint.length > 0 ? 'uncommitted' : 'branch'
}

export interface EvidencePatchFile {
  diff: string
  path: string
  /** Lines dropped from this file's diff by the line cap. */
  truncatedLines: number
}

export interface EvidencePatch {
  files: EvidencePatchFile[]
  scope: HermesReviewScope
  /** Changed files in scope, including the ones not read. */
  totalFiles: number
}

export function boundDiff(text: string, maxLines: number): { diff: string; truncatedLines: number } {
  const lines = text.split('\n')

  if (lines.length <= maxLines) {
    return { diff: text, truncatedLines: 0 }
  }

  return { diff: lines.slice(0, maxLines).join('\n'), truncatedLines: lines.length - maxLines }
}

export interface EvidenceReplay {
  /** Drift judged from the same diff reads the patch below displays. */
  drift: EvidenceDrift | null
  patch: EvidencePatch
}

/**
 * Bounded local read of the patch in the recorded folder plus its drift
 * warning, both derived from ONE read per file. Null without a git bridge.
 */
export async function loadEvidenceReplay(
  git: EvidenceGitReader | null | undefined,
  recorded: EvidenceWorkspace,
  limits: Partial<EvidencePatchLimits> = {}
): Promise<EvidenceReplay | null> {
  const review = git?.review
  const bounds = { ...EVIDENCE_PATCH_LIMITS, ...limits }

  if (!git || !review?.list || !review.diff) {
    return null
  }

  const scope = evidencePatchScope(recorded)
  const readUncommitted = changeReader(git, recorded.cwd, 'uncommitted')
  const current = await readWorkspace(git, recorded.cwd, readUncommitted)
  const shared = scope === 'uncommitted' && current

  const listed = shared ? current.files : (await review.list(recorded.cwd, scope)).files
  const read = shared ? readUncommitted : changeReader(git, recorded.cwd, scope)
  const files: EvidencePatchFile[] = []
  let chars = 0

  for (const file of listed.slice(0, bounds.maxFiles)) {
    if (chars >= bounds.maxChars) {
      break
    }

    const raw = await read(file.path)
    const bounded = boundDiff(raw.slice(0, bounds.maxChars - chars), bounds.maxFileLines)
    const cut = raw.length > bounds.maxChars - chars

    chars += bounded.diff.length
    files.push({ diff: bounded.diff, path: file.path, truncatedLines: bounded.truncatedLines + (cut ? 1 : 0) })
  }

  return {
    drift: workspaceDrift(recorded, current?.workspace ?? null),
    patch: { files, scope, totalFiles: listed.length }
  }
}

/** Omitted frame indices (0-based) as sorted inclusive ranges, ignoring any past `total`. */
export function omissionRanges(omitted: ReadonlySet<number>, total: number): Array<[number, number]> {
  const sorted = [...omitted].filter(index => index >= 0 && index < total).sort((a, b) => a - b)
  const ranges: Array<[number, number]> = []

  for (const index of sorted) {
    const last = ranges.at(-1)

    if (last && index === last[1] + 1) {
      last[1] = index
    } else {
      ranges.push([index, index])
    }
  }

  return ranges
}

/** 1-based human list: "3, 7–9". */
export function formatOmissionRanges(ranges: ReadonlyArray<[number, number]>): string {
  return ranges.map(([from, to]) => (from === to ? `${from + 1}` : `${from + 1}–${to + 1}`)).join(', ')
}
