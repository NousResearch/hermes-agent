/**
 * Version-bound edit notes for generated HTML artifact previews.
 *
 * The artifact frame stays `sandbox="allow-scripts"` (opaque origin, no host
 * access). While notes mode is on, a tiny picker script is appended to the
 * document. It can only post a *target descriptor* (element / text / area)
 * back to the host. The host accepts it only when:
 *   - `event.source` is the exact frame window currently mounted,
 *   - the per-mount nonce matches,
 *   - the version hash matches the version on screen (stale frames refused),
 *   - notes mode is armed, and the payload has the expected shape.
 * Note text is always typed in the host, and notes only reach the composer
 * when the user presses Add to composer — nothing is ever submitted.
 */

import { randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

export const ARTIFACT_NOTE_MESSAGE = 'hermes-artifact-note-pick'

const MAX_LABEL = 200
const MAX_QUOTE = 500
const MAX_NOTE = 2000
const MAX_NOTES = 50

export type ArtifactNoteKind = 'area' | 'element' | 'text'

export interface ArtifactNoteRect {
  height: number
  width: number
  x: number
  y: number
}

export interface ArtifactNotePick {
  kind: ArtifactNoteKind
  /** Short CSS-ish path of the picked element (element/text picks). */
  label: string
  /** Selected text (text picks only). */
  quote: string
  rect: ArtifactNoteRect
}

export interface ArtifactNote extends ArtifactNotePick {
  artifactId: string
  id: string
  note: string
  versionHash: string
  /** 1-based version number at the time the note was made. */
  versionNumber: number
}

export interface ArtifactNoteChannel {
  armed: boolean
  hash: string
  nonce: string
  source: MessageEventSource | null
}

export type ArtifactNoteVerdict =
  | { ok: true; pick: ArtifactNotePick }
  | { ok: false; reason: 'disarmed' | 'foreign' | 'malformed' | 'stale' }

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

const clip = (value: unknown, max: number): string | null => (typeof value === 'string' ? value.slice(0, max) : null)

function readRect(value: unknown): ArtifactNoteRect | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const row = value as Record<string, unknown>

  if (!finite(row.x) || !finite(row.y) || !finite(row.width) || !finite(row.height)) {
    return null
  }

  if (row.width < 0 || row.height < 0) {
    return null
  }

  return {
    height: Math.round(row.height),
    width: Math.round(row.width),
    x: Math.round(row.x),
    y: Math.round(row.y)
  }
}

const KINDS = new Set<ArtifactNoteKind>(['area', 'element', 'text'])

/** Judge one inbound frame message against the currently mounted channel. */
export function validateArtifactNoteMessage(
  event: Pick<MessageEvent<unknown>, 'data' | 'source'>,
  channel: ArtifactNoteChannel
): ArtifactNoteVerdict {
  if (!channel.source || event.source !== channel.source) {
    return { ok: false, reason: 'foreign' }
  }

  const data = event.data

  if (!data || typeof data !== 'object' || (data as Record<string, unknown>).type !== ARTIFACT_NOTE_MESSAGE) {
    return { ok: false, reason: 'malformed' }
  }

  const row = data as Record<string, unknown>

  if (row.nonce !== channel.nonce) {
    return { ok: false, reason: 'foreign' }
  }

  if (row.hash !== channel.hash) {
    return { ok: false, reason: 'stale' }
  }

  if (!channel.armed) {
    return { ok: false, reason: 'disarmed' }
  }

  const kind = row.kind as ArtifactNoteKind
  const rect = readRect(row.rect)
  const label = clip(row.label, MAX_LABEL)
  const quote = clip(row.quote ?? '', MAX_QUOTE)

  if (!KINDS.has(kind) || !rect || label === null || quote === null) {
    return { ok: false, reason: 'malformed' }
  }

  return { ok: true, pick: { kind, label, quote: kind === 'text' ? quote : '', rect } }
}

export const createArtifactNoteNonce = () => randomUuid()

/**
 * Picker installed in the artifact document while notes mode is on. Built by
 * concatenation (never a template literal around page source). Click picks an
 * element, a non-empty selection picks text, Shift+drag picks an area. The
 * script removes its own element so later page code cannot read the nonce
 * from the DOM.
 */
export function artifactNotePickerScript(nonce: string, hash: string): string {
  const meta = JSON.stringify({ hash, nonce, type: ARTIFACT_NOTE_MESSAGE })

  return (
    '<script>(function(){' +
    'var meta=' +
    meta.replace(/</g, '\\u003c') +
    ';' +
    'try{document.currentScript&&document.currentScript.remove();}catch(e){}' +
    'function path(el){var out=[];while(el&&el.nodeType===1&&out.length<4){var s=el.tagName.toLowerCase();' +
    "if(el.id){s+='#'+el.id;out.unshift(s);break;}" +
    "if(el.classList&&el.classList.length){s+='.'+Array.prototype.slice.call(el.classList,0,2).join('.');}" +
    "out.unshift(s);el=el.parentElement;}return out.join(' > ');}" +
    'function box(r){return {x:r.left,y:r.top,width:r.width,height:r.height};}' +
    'function post(kind,label,quote,rect){parent.postMessage({type:meta.type,nonce:meta.nonce,hash:meta.hash,kind:kind,label:label,quote:quote,rect:rect},"*");}' +
    'var drag=null;' +
    "document.addEventListener('mousedown',function(e){if(e.shiftKey){drag={x:e.clientX,y:e.clientY};e.preventDefault();}},true);" +
    "document.addEventListener('mouseup',function(e){if(!drag)return;var d=drag;drag=null;" +
    'var r={x:Math.min(d.x,e.clientX),y:Math.min(d.y,e.clientY),width:Math.abs(e.clientX-d.x),height:Math.abs(e.clientY-d.y)};' +
    "if(r.width>4&&r.height>4){post('area','','',r);}},true);" +
    "document.addEventListener('click',function(e){if(e.shiftKey)return;e.preventDefault();e.stopPropagation();" +
    'var sel=window.getSelection&&window.getSelection();var text=sel?String(sel).trim():"";' +
    "if(text&&sel.rangeCount){post('text',path(sel.anchorNode&&sel.anchorNode.parentElement),text,box(sel.getRangeAt(0).getBoundingClientRect()));return;}" +
    "var el=e.target;if(!el||el.nodeType!==1)return;post('element',path(el),'',box(el.getBoundingClientRect()));},true);" +
    "var st=document.createElement('style');st.textContent='*:hover{outline:2px solid rgba(37,99,235,.7)!important;outline-offset:1px;cursor:crosshair!important}';" +
    '(document.head||document.documentElement).appendChild(st);' +
    '})();</script>'
  )
}

/** Append the picker to a composed artifact document. */
export function withArtifactNotePicker(html: string, nonce: string, hash: string): string {
  const script = artifactNotePickerScript(nonce, hash)
  const index = html.toLowerCase().lastIndexOf('</body>')

  return index >= 0 ? html.slice(0, index) + script + html.slice(index) : html + script
}

/** Pending notes per artifact id. Session-local; nothing persists or sends. */
export const $artifactNotes = atom<Record<string, ArtifactNote[]>>({})

export function addArtifactNote(input: Omit<ArtifactNote, 'id'>): ArtifactNote | null {
  const note = input.note.trim().slice(0, MAX_NOTE)

  if (!note) {
    return null
  }

  const current = $artifactNotes.get()[input.artifactId] ?? []

  if (current.length >= MAX_NOTES) {
    return null
  }

  const created: ArtifactNote = { ...input, id: randomUuid(), note }
  $artifactNotes.set({ ...$artifactNotes.get(), [input.artifactId]: [...current, created] })

  return created
}

export function removeArtifactNote(artifactId: string, id: string) {
  const current = $artifactNotes.get()[artifactId] ?? []
  $artifactNotes.set({ ...$artifactNotes.get(), [artifactId]: current.filter(note => note.id !== id) })
}

export function clearArtifactNotes(artifactId: string) {
  const next = { ...$artifactNotes.get() }
  delete next[artifactId]
  $artifactNotes.set(next)
}

// Titles, selectors and quotes are page data, not user-authored edit instructions.
// Keep them on one line and escape their delimiters without changing the user's own note.
const quotePageText = (value: string) => JSON.stringify(value.replace(/[\u2028-\u202e\u2066-\u2069]/gu, ' '))

const describeTarget = (note: ArtifactNote): string => {
  const label = quotePageText(note.label).slice(1, -1).replaceAll('`', '\\u0060')

  if (note.kind === 'text') {
    return `text ${quotePageText(note.quote)}${label ? ` in \`${label}\`` : ''}`
  }

  if (note.kind === 'area') {
    const { height, width, x, y } = note.rect

    return `area ${width}×${height} at (${x}, ${y})`
  }

  return `element \`${label || 'unknown'}\``
}

/**
 * Composer text for a batch. Every note names the version (number + short
 * hash) it was made on, so switching versions before sending never
 * re-targets a note at different content.
 */
export function formatArtifactNotesPrompt(title: string, notes: readonly ArtifactNote[]): string {
  const versions = [...new Set(notes.map(note => `v${note.versionNumber}`))]
  const lines = [`Edit notes for artifact ${quotePageText(title)} (made on ${versions.join(', ')}):`]

  notes.forEach((note, index) => {
    lines.push(
      `${index + 1}. [v${note.versionNumber} · ${note.versionHash.slice(0, 8)}] ${describeTarget(note)}: ${note.note}`
    )
  })

  return lines.join('\n')
}
