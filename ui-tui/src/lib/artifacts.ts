// Saved implementation artifacts for the terminal browser (`/artifacts`, Ctrl+N): the markdown
// plans `/plan` writes under `<workspace>/.hermes/plans/`, their heading outline, and a text-only
// rendering that never forwards terminal escapes (inline-image protocols included) from the file.

import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'

export const PLANS_DIR = join('.hermes', 'plans')

export interface ArtifactEntry {
  mtimeMs: number
  name: string
  path: string
}

export interface ArtifactHeading {
  level: number
  /** 0-based index into the rendered lines. */
  line: number
  title: string
}

export interface ArtifactDoc {
  headings: ArtifactHeading[]
  lines: string[]
}

export type ArtifactRead = { doc: ArtifactDoc; ok: true } | { ok: false; reason: 'missing' | 'unreadable' }

/** Newest first; a missing or unreadable plans folder is simply empty. */
export function listPlanArtifacts(cwd: string): ArtifactEntry[] {
  const dir = join(cwd, PLANS_DIR)
  let names: string[]

  try {
    names = readdirSync(dir)
  } catch {
    return []
  }

  return names
    .filter(name => name.toLowerCase().endsWith('.md'))
    .flatMap(name => {
      const path = join(dir, name)

      try {
        const st = statSync(path)

        return st.isFile() ? [{ mtimeMs: st.mtimeMs, name, path }] : []
      } catch {
        return []
      }
    })
    .sort((a, b) => b.mtimeMs - a.mtimeMs || a.name.localeCompare(b.name))
}

// ESC/CSI/OSC/DCS/APC/PM/SOS sequences (kitty graphics is APC, sixel is DCS, iTerm images are OSC),
// then any remaining C0/C1 control byte except tab.
const ESCAPE_SEQ =
  // eslint-disable-next-line no-control-regex -- stripping escapes is the point
  /\x1b(?:\[[0-?]*[ -/]*[@-~]|[\]PX^_][\s\S]*?(?:\x07|\x1b\\|$)|[@-Z\\-_])|[\x90\x9b\x9d\x9e\x9f][\s\S]*?(?:\x07|\x9c|$)/g
// eslint-disable-next-line no-control-regex -- stripping controls is the point
const CONTROL = /[\x00-\x08\x0b-\x1f\x7f-\x9f]/g

/** A file line made safe to paint: escapes and control bytes dropped, tabs expanded. */
export const textSafe = (line: string): string =>
  line.replace(ESCAPE_SEQ, '').replace(CONTROL, '').replaceAll('\t', '  ')

const FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([\w+-]*)/
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/
const DIAGRAMS = new Set(['mermaid', 'plantuml', 'dot', 'graphviz', 'd2'])

/** Lines to paint plus the ATX heading outline (headings inside code fences are not headings).
 *  Diagram fences get a one-line label and stay as their source text. */
export function parseArtifact(text: string, diagramLabel: (lang: string) => string): ArtifactDoc {
  const lines: string[] = []
  const headings: ArtifactHeading[] = []
  let fence: null | string = null

  for (const raw of text.replace(/\r\n?/g, '\n').split('\n')) {
    const line = textSafe(raw)
    const open = FENCE.exec(line)

    if (fence) {
      if (open && open[1]![0] === fence[0] && open[1]!.length >= fence.length && !open[2]) {
        fence = null
      }

      lines.push(line)

      continue
    }

    if (open) {
      fence = open[1]!
      const lang = open[2]!.toLowerCase()

      if (DIAGRAMS.has(lang)) {
        lines.push(diagramLabel(lang))
      }

      lines.push(line)

      continue
    }

    const heading = HEADING.exec(line)

    if (heading && heading[2]) {
      headings.push({ level: heading[1]!.length, line: lines.length, title: heading[2] })
    }

    lines.push(line)
  }

  return { headings, lines }
}

export function readArtifact(path: string, diagramLabel: (lang: string) => string): ArtifactRead {
  try {
    return { doc: parseArtifact(readFileSync(path, 'utf8'), diagramLabel), ok: true }
  } catch (e) {
    return { ok: false, reason: (e as NodeJS.ErrnoException)?.code === 'ENOENT' ? 'missing' : 'unreadable' }
  }
}

// Pending review is session-only: a plan written or changed since this TUI started that you have
// not opened here yet.
const startedAt = Date.now()
const reviewed = new Map<string, number>()

export const isPendingReview = (entry: ArtifactEntry, since = startedAt): boolean =>
  entry.mtimeMs >= since && reviewed.get(entry.path) !== entry.mtimeMs

export const markReviewed = (entry: ArtifactEntry) => void reviewed.set(entry.path, entry.mtimeMs)
