import { atom } from 'nanostores'

/** One end of a selection: 1-based line, 1-based column counted in UTF-16 units (CodeMirror's). */
export interface SelectionPoint {
  col: number
  line: number
}

/** An editor selection captured at the moment the user sent it. Client-side provenance: the
 *  Desktop editor knows the buffer version and whether the text is saved; ACP has no field for
 *  either, so this rides only on Hermes's own editor. */
export interface SentSelection {
  /** Absolute path of the edited file. */
  path: string
  from: SelectionPoint
  to: SelectionPoint
  /** Character offsets into the buffer at send time, for exact re-selection. */
  fromOffset: number
  toOffset: number
  text: string
  /** Edit counter of the buffer when sent; bumps on every change. */
  version: number
  /** The buffer differed from the saved file when sent. */
  unsaved: boolean
  /** The chat's workspace (cwd) the selection was sent from. */
  workspace: string
}

// Credential files the gateway refuses as @-references (agent/context_references.py
// _ensure_reference_path_allowed, hermes_cli/web_routers/files.py _is_sensitive_filename).
// The unsaved text never touches the gateway's resolver, so the editor refuses them before send.
const DENIED_BASENAMES = new Set([
  '.envrc',
  '.netrc',
  '.npmrc',
  '.pypirc',
  '.git-credentials',
  'auth.json',
  'auth.lock',
  'credentials',
  'vault.key',
  '.anthropic_oauth.json',
  'google_token.json',
  'google_client_secret.json'
])

const DENIED_DIR_RUNS = [['.ssh'], ['.aws'], ['.gnupg'], ['.kube'], ['.docker'], ['.config', 'gh'], ['mcp-tokens']]

/** True when the file must never be attached from the editor (credential stores, `.env*`). */
export function selectionDenied(path: string): boolean {
  const parts = path.split(/[\\/]+/).filter(Boolean).map(part => part.toLowerCase())
  const base = parts.at(-1) ?? ''

  if (base === '.env' || base.startsWith('.env.') || DENIED_BASENAMES.has(base)) {
    return true
  }

  return DENIED_DIR_RUNS.some(run =>
    parts.slice(0, -1).some((_, index) => run.every((segment, offset) => parts[index + offset] === segment))
  )
}

function relativeTo(path: string, workspace: string): string {
  const root = workspace.replace(/[\\/]+$/, '')

  return root && path.startsWith(`${root}/`) ? path.slice(root.length + 1) : path
}

function fence(text: string): string {
  let ticks = '```'

  while (text.includes(ticks)) {
    ticks += '`'
  }

  return ticks
}

/** The composer text for a sent selection: a `@line:` ref (the gateway inlines the SAVED lines,
 *  with its own deny check) followed by the exact buffer text with its provenance. */
export function selectionComposerText(selection: SentSelection): string {
  const rel = relativeTo(selection.path, selection.workspace)
  const { from, to } = selection
  const lines = to.line > from.line ? `${from.line}-${to.line}` : `${from.line}`
  const provenance = [
    `selection ${rel}`,
    `${from.line}:${from.col}-${to.line}:${to.col}`,
    `buffer v${selection.version}`,
    selection.unsaved ? 'unsaved edits' : 'saved',
    `workspace ${selection.workspace || '(none)'}`
  ].join(' · ')
  const ticks = fence(selection.text)

  return `@line:${rel}:${lines}\n${provenance}\n${ticks}\n${selection.text}\n${ticks}\n`
}

/** A sent selection is stale once the buffer no longer holds the same text at the same offsets. */
export function selectionStale(selection: SentSelection, buffer: string): boolean {
  return buffer.slice(selection.fromOffset, selection.toOffset) !== selection.text
}

/** Selections sent from the editor, newest last, keyed by path for the reveal action. */
export const $sentSelections = atom<readonly SentSelection[]>([])

export function recordSentSelection(selection: SentSelection) {
  $sentSelections.set([...$sentSelections.get().filter(item => item.path !== selection.path), selection])
}

export function lastSentSelection(path: string): SentSelection | undefined {
  return $sentSelections.get().findLast(item => item.path === path)
}
