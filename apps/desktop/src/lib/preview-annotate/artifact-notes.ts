/**
 * Comments on a generated page (an HTML artifact), each bound to the exact
 * version it was written on.
 *
 * The page runs in an opaque-origin sandbox, so the host never reads its DOM
 * and never listens to it: a comment is an area the user drew on a host
 * overlay above the frame, stored as fractions of the frame so it survives a
 * resize. Nothing the page posts can create, edit or send one.
 *
 * Switching versions keeps every comment where it was written. Packing names
 * that version and its content fingerprint, so a batch written on v2 and sent
 * while v3 is on screen still tells the agent which page it was about.
 */

/** Fractions of the frame's width/height, 0..1. */
export interface ArtifactNoteArea {
  height: number
  width: number
  x: number
  y: number
}

export interface ArtifactNote {
  area: ArtifactNoteArea
  id: string
  note: string
  number: number
  /** Content fingerprint of the version the comment was written on. */
  versionHash: string
  /** 1-based version number as shown in the stepper. */
  versionNumber: number
}

export interface ArtifactNoteStack {
  nextNumber: number
  notes: ArtifactNote[]
}

export type ArtifactNoteDraft = Omit<ArtifactNote, 'id' | 'number'>

export function emptyArtifactNoteStack(): ArtifactNoteStack {
  return { nextNumber: 1, notes: [] }
}

/**
 * Stable, short fingerprint of one version's content (FNV-1a, 64-bit as two
 * 32-bit lanes). Not a security hash: it only has to tell two versions of the
 * same page apart in a prompt, synchronously, on every platform.
 */
export function artifactVersionHash(content: string): string {
  let a = 0x811c9dc5
  let b = 0xcbf29ce4

  for (let i = 0; i < content.length; i++) {
    const code = content.charCodeAt(i)
    a = Math.imul(a ^ code, 0x01000193) >>> 0
    b = Math.imul(b ^ (code + i), 0x01000193) >>> 0
  }

  return (a.toString(16).padStart(8, '0') + b.toString(16).padStart(8, '0')).slice(0, 12)
}

const clamp01 = (value: number) => (Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0)

/** Normalise a drawn area: clamp into the frame, never negative or empty. */
export function normaliseArtifactArea(area: ArtifactNoteArea): ArtifactNoteArea {
  const x = clamp01(area.x)
  const y = clamp01(area.y)

  return {
    height: Math.max(0, Math.min(1 - y, clamp01(area.height))),
    width: Math.max(0, Math.min(1 - x, clamp01(area.width))),
    x,
    y
  }
}

export function addArtifactNote(stack: ArtifactNoteStack, draft: ArtifactNoteDraft): ArtifactNoteStack {
  const note: ArtifactNote = {
    ...draft,
    area: normaliseArtifactArea(draft.area),
    id: `artifact-note-${stack.nextNumber}`,
    note: draft.note.trim(),
    number: stack.nextNumber
  }

  return { nextNumber: stack.nextNumber + 1, notes: [...stack.notes, note] }
}

export function removeArtifactNote(stack: ArtifactNoteStack, id: string): ArtifactNoteStack {
  return { ...stack, notes: stack.notes.filter(note => note.id !== id) }
}

/** Clear a sent batch; numbers keep counting so a later batch never reuses one. */
export function clearArtifactNotes(stack: ArtifactNoteStack): ArtifactNoteStack {
  return { ...stack, notes: [] }
}

export function artifactNotesForVersion(stack: ArtifactNoteStack, versionHash: string): ArtifactNote[] {
  return stack.notes.filter(note => note.versionHash === versionHash)
}

const pct = (value: number) => `${Math.round(value * 100)}%`

function areaLine(area: ArtifactNoteArea): string {
  const point = area.width < 0.02 && area.height < 0.02

  return point
    ? `Spot at ${pct(area.x)} from the left, ${pct(area.y)} from the top of the page view`
    : `Area from ${pct(area.x)}, ${pct(area.y)} to ${pct(area.x + area.width)}, ${pct(area.y + area.height)} of the page view (left, top → right, bottom)`
}

export interface ArtifactNotesPromptInput {
  /** Fingerprint of the version currently on screen, if different from any note's. */
  currentVersionHash: string
  currentVersionNumber: number
  notes: readonly ArtifactNote[]
  title: string
}

/**
 * Text for the composer. Every comment names its own version and fingerprint;
 * when any comment was written on a version other than the one on screen the
 * header says so, so the agent edits the right base instead of guessing.
 */
export function artifactNotesPrompt({
  currentVersionHash,
  currentVersionNumber,
  notes,
  title
}: ArtifactNotesPromptInput): string {
  if (!notes.length) {
    return ''
  }

  const count = notes.length
  const versions = [...new Set(notes.map(note => note.versionNumber))].sort((a, b) => a - b)
  const stale = notes.some(note => note.versionHash !== currentVersionHash)

  const header = [
    `I left ${count === 1 ? 'a comment' : `${count} comments`} on the generated page “${title}”.`,
    `Each comment names the version it was written on (${versions.map(v => `v${v}`).join(', ')}).`,
    stale
      ? `The preview now shows v${currentVersionNumber} (${currentVersionHash}); apply each comment to the version it names, and say where the spot no longer exists.`
      : 'Address them and keep the scope narrow.'
  ].join(' ')

  const body = notes.map(note =>
    [
      `Comment ${note.number} — on v${note.versionNumber} (${note.versionHash})`,
      areaLine(note.area),
      note.note ? `Note: ${note.note}` : ''
    ]
      .filter(Boolean)
      .join('\n')
  )

  return [header, '', body.join('\n\n')].join('\n')
}
