// foreground-note.ts — read the selection in the foreground Apple Notes window,
// once, on an explicit user click, and freeze a bounded excerpt.
//
// Contract:
// - Read-only. Nothing is typed, clicked or scripted into Notes; the native
//   provider only reads the focused text element's value and selection range.
// - Never the clipboard, never a background poll or index: one read per click.
// - Fail closed. A frontmost app that is not Notes, two Notes windows sharing
//   the foreground title, a foreground window that changed during the read, a
//   locked note (no readable text body) or an empty selection all return no
//   text at all.
// - Frozen and bounded. The excerpt (selection plus a little neighbouring
//   text, both capped) is built here and handed to the renderer as plain text;
//   later window switches cannot change what was reviewed.
//
// The native boundary is `ForegroundNoteNative` (window enumeration + the
// focused-text read). macOS uses get-windows plus a fixed read-only
// Accessibility query through `osascript`; development builds may substitute a
// synthetic JSON fixture at exactly that boundary so the flow can be exercised
// on hosts without Apple Notes.

import { execFile } from 'node:child_process'
import fs from 'node:fs'

import type { EnumeratedWindow, EnumerationFailure } from './window-below'

/** Owner names Apple Notes reports through window enumeration. */
export const NOTES_APP_NAMES: ReadonlySet<string> = new Set(['Notes'])

export const NOTE_SELECTION_MAX_CHARS = 4000
export const NOTE_NEIGHBOR_MAX_CHARS = 400

/** What the native provider saw in one Notes process's focused text element. */
export interface NativeNoteRead {
  app: string
  /** Title of that process's front window, as Accessibility reports it. */
  title: string
  pid: number
  /** How many of that process's windows carry exactly `title`. */
  sameTitleWindows: number
  /** True when the focused element is not a readable note body (locked note, list, search field). */
  locked: boolean
  text: string
  selectionStart: number
  selectionLength: number
}

export interface ForegroundNoteNative {
  enumerate: () => Promise<EnumeratedWindow[] | EnumerationFailure>
  read: (pid: number) => Promise<NativeNoteRead | EnumerationFailure>
}

export interface ForegroundNoteExcerpt {
  after: string
  before: string
  selection: string
  /** "Notes — <title>", shown on the chip and sent with the text. */
  source: string
  truncated: boolean
}

export type ForegroundNoteFailure =
  | 'ambiguous'
  | 'changed'
  | 'locked'
  | 'no-selection'
  | 'not-notes'
  | 'unavailable'
  | 'unsupported'

export type ForegroundNoteResult =
  | { excerpt: ForegroundNoteExcerpt; ok: true }
  | { ok: false; reason: ForegroundNoteFailure }

const isFailure = (value: unknown): value is EnumerationFailure =>
  typeof value === 'object' && value !== null && 'reason' in value

/** The first visible window that is not ours: the app the user was just in. */
export function frontmostOtherWindow(windows: EnumeratedWindow[], selfPid: number): EnumeratedWindow | null {
  return windows.find(w => w.pid !== selfPid && w.pid > 0 && w.bounds.width > 0 && w.bounds.height > 0) ?? null
}

/** Cut a selection plus bounded neighbouring text out of a note body. */
export function freezeNoteExcerpt(
  read: NativeNoteRead,
  limits = { neighbor: NOTE_NEIGHBOR_MAX_CHARS, selection: NOTE_SELECTION_MAX_CHARS }
): ForegroundNoteResult {
  if (read.locked) {
    return { ok: false, reason: 'locked' }
  }

  const text = typeof read.text === 'string' ? read.text : ''
  const start = Math.max(0, Math.min(text.length, Math.trunc(read.selectionStart)))
  const end = Math.max(start, Math.min(text.length, start + Math.max(0, Math.trunc(read.selectionLength))))
  const rawSelection = text.slice(start, end)

  if (!rawSelection.trim()) {
    return { ok: false, reason: 'no-selection' }
  }

  const selection = rawSelection.slice(0, limits.selection)
  const beforeStart = Math.max(0, start - limits.neighbor)
  const before = text.slice(beforeStart, start)
  const after = end - start > limits.selection ? '' : text.slice(end, end + limits.neighbor)
  const truncated = rawSelection.length > limits.selection || beforeStart > 0 || end + limits.neighbor < text.length

  return {
    ok: true,
    excerpt: {
      after,
      before,
      selection,
      source: `${read.app.trim() || 'Notes'} \u2014 ${read.title.trim()}`,
      truncated
    }
  }
}

/**
 * One explicit read of the foreground note. Enumerates, reads, then enumerates
 * again: the answer stands only if the same Notes window was in front on both
 * sides of the read.
 */
export async function readForegroundNote(native: ForegroundNoteNative, selfPid: number): Promise<ForegroundNoteResult> {
  const first = await native.enumerate()

  if (isFailure(first)) {
    return { ok: false, reason: 'unavailable' }
  }

  const front = frontmostOtherWindow(first, selfPid)

  if (!front || !NOTES_APP_NAMES.has(front.app.trim())) {
    return { ok: false, reason: 'not-notes' }
  }

  const read = await native.read(front.pid)

  if (isFailure(read)) {
    return { ok: false, reason: 'unavailable' }
  }

  const title = read.title.trim()

  if (read.pid !== front.pid || !title) {
    return { ok: false, reason: 'changed' }
  }

  // Two windows with the foreground title are indistinguishable to the reader.
  if (read.sameTitleWindows !== 1 || first.filter(w => w.pid === front.pid && w.title.trim() === title).length > 1) {
    return { ok: false, reason: 'ambiguous' }
  }

  // Titles may be withheld by the OS (macOS Screen Recording); when present they must agree.
  if (front.title.trim() && front.title.trim() !== title) {
    return { ok: false, reason: 'changed' }
  }

  const second = await native.enumerate()
  const after = isFailure(second) ? null : frontmostOtherWindow(second, selfPid)

  if (!after || after.pid !== front.pid || after.id !== front.id || after.title.trim() !== front.title.trim()) {
    return { ok: false, reason: 'changed' }
  }

  return freezeNoteExcerpt(read)
}

// Read-only Accessibility query. The pid is the only input and arrives as argv.
const MAC_READ_SCRIPT = `
function run(argv) {
  var pid = Number(argv[0]);
  var se = Application('System Events');
  var procs = se.processes.whose({ unixId: pid });
  if (procs.length !== 1) return JSON.stringify({ reason: 'process not found' });
  var p = procs[0];
  if (p.windows.length < 1) return JSON.stringify({ reason: 'no window' });
  var title = String(p.windows[0].name() || '');
  var same = p.windows.whose({ name: title }).length;
  var base = { app: String(p.name()), title: title, pid: pid, sameTitleWindows: same, locked: true, text: '', selectionStart: 0, selectionLength: 0 };
  var el;
  try { el = p.attributes.byName('AXFocusedUIElement').value(); } catch (e) { return JSON.stringify(base); }
  var role = '';
  try { role = String(el.role()); } catch (e) { return JSON.stringify(base); }
  if (role !== 'AXTextArea') return JSON.stringify(base);
  var value = '';
  var range = null;
  try { value = String(el.value() || ''); range = el.attributes.byName('AXSelectedTextRange').value(); } catch (e) { return JSON.stringify(base); }
  var start = 0, length = 0;
  if (range && range.length === 2) { start = Number(range[0]); length = Number(range[1]) - Number(range[0]) + 1; }
  base.locked = false; base.text = value; base.selectionStart = start; base.selectionLength = length;
  return JSON.stringify(base);
}
`

function macRead(pid: number): Promise<NativeNoteRead | EnumerationFailure> {
  return new Promise(resolve => {
    execFile(
      '/usr/bin/osascript',
      ['-l', 'JavaScript', '-e', MAC_READ_SCRIPT, String(pid)],
      { encoding: 'utf8', maxBuffer: 4 * 1024 * 1024, timeout: 4000 },
      (error, stdout) => {
        if (error) {
          resolve({ reason: `the Notes reader failed: ${error.message}` })

          return
        }

        try {
          const parsed = JSON.parse(String(stdout).trim()) as NativeNoteRead | EnumerationFailure
          resolve(parsed)
        } catch {
          resolve({ reason: 'the Notes reader returned no answer' })
        }
      }
    )
  })
}

interface NoteFixture {
  reads?: Record<string, NativeNoteRead>
  windows?: EnumeratedWindow[]
}

/**
 * Synthetic native boundary for development builds: a JSON file holding the
 * enumerated windows and per-pid reads. Re-read on every call so a test can
 * switch the "foreground" between reads.
 */
export function fixtureNative(fixturePath: string): ForegroundNoteNative {
  const load = (): NoteFixture | null => {
    try {
      return JSON.parse(fs.readFileSync(fixturePath, 'utf8')) as NoteFixture
    } catch {
      return null
    }
  }

  return {
    enumerate: async () => load()?.windows ?? { reason: 'fixture unreadable' },
    read: async pid => load()?.reads?.[String(pid)] ?? { reason: 'fixture has no read for that window' }
  }
}

export function resolveForegroundNoteNative(opts: {
  enumerate: ForegroundNoteNative['enumerate']
  env: NodeJS.ProcessEnv
  isPackaged: boolean
  platform: string
}): ForegroundNoteNative | null {
  const fixture = opts.env.HERMES_DESKTOP_NOTE_READER_FIXTURE

  if (!opts.isPackaged && fixture) {
    return fixtureNative(fixture)
  }

  if (opts.platform === 'darwin') {
    return { enumerate: opts.enumerate, read: macRead }
  }

  return null
}

interface IpcMainLike {
  handle: (channel: string, listener: (...args: unknown[]) => unknown) => void
}

export function registerForegroundNoteIpc(ipcMain: IpcMainLike, native: ForegroundNoteNative | null, selfPid: number) {
  ipcMain.handle('hermes:foreground-note:supported', () => native !== null)
  ipcMain.handle('hermes:foreground-note:read', async (): Promise<ForegroundNoteResult> => {
    if (!native) {
      return { ok: false, reason: 'unsupported' }
    }

    try {
      return await readForegroundNote(native, selfPid)
    } catch {
      return { ok: false, reason: 'unavailable' }
    }
  })
}
