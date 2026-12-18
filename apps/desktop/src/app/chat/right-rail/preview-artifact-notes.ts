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
export const MAX_NOTES = 50

export type ArtifactNoteKind = 'area' | 'element' | 'text'

export interface ArtifactNoteRect {
  height: number
  width: number
  x: number
  y: number
}

export interface ArtifactNoteScroll {
  x: number
  y: number
}

export interface ArtifactNotePick {
  kind: ArtifactNoteKind
  /**
   * Shortest CSS path that matches only the picked node (element/text picks).
   * Identical siblings carry `:nth-of-type(n)`, so they never share a label.
   */
  label: string
  /** Selected text (text picks only). */
  quote: string
  /** Viewport-relative box of the pick. */
  rect: ArtifactNoteRect
  /** Document scroll offset when an area was drawn (area picks only). */
  scroll?: ArtifactNoteScroll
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

function readScroll(value: unknown): ArtifactNoteScroll | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const row = value as Record<string, unknown>

  return finite(row.x) && finite(row.y) ? { x: Math.round(row.x), y: Math.round(row.y) } : null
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

  if (kind !== 'area') {
    return { ok: true, pick: { kind, label, quote: kind === 'text' ? quote : '', rect } }
  }

  const scroll = readScroll(row.scroll)

  return scroll ? { ok: true, pick: { kind, label: '', quote: '', rect, scroll } } : { ok: false, reason: 'malformed' }
}

export const createArtifactNoteNonce = () => randomUuid()

/**
 * Picker installed in the artifact document while notes mode is on. Built by
 * concatenation (never a template literal around page source). Click picks an
 * element, a non-empty selection picks text, Shift+drag picks an area. The
 * script removes its own element so later page code cannot read the nonce
 * from the DOM.
 *
 * Element labels walk up from the target until the path matches exactly one
 * node (or an id anchors it); a segment with same-tag siblings carries
 * `:nth-of-type(n)`, so two identical cards never yield the same label. Area
 * picks carry the document scroll offset, since their rect is viewport-relative.
 */
export function artifactNotePickerScript(nonce: string, hash: string): string {
  const meta = JSON.stringify({ hash, nonce, type: ARTIFACT_NOTE_MESSAGE })

  return (
    '<script>(function(){' +
    'var meta=' +
    meta.replace(/</g, '\\u003c') +
    ';' +
    'try{document.currentScript&&document.currentScript.remove();}catch(e){}' +
    // CSS.escape keeps page-chosen ids/classes from breaking the uniqueness query.
    "function esc(v){v=String(v);return window.CSS&&CSS.escape?CSS.escape(v):v.replace(/[^a-zA-Z0-9_-]/g,function(c){return '\\\\'+c;});}" +
    "function seg(el){var s=el.tagName.toLowerCase();if(el.id)return s+'#'+esc(el.id);" +
    "if(el.classList&&el.classList.length){s+='.'+Array.prototype.slice.call(el.classList,0,2).map(esc).join('.');}" +
    'var p=el.parentElement,n=0,i=0;if(p){for(var c=p.firstElementChild;c;c=c.nextElementSibling){if(c.tagName===el.tagName){n++;if(c===el)i=n;}}}' +
    "if(n>1)s+=':nth-of-type('+i+')';return s;}" +
    'function unique(q){try{return document.querySelectorAll(q).length===1;}catch(e){return false;}}' +
    'function path(el){var out=[];while(el&&el.nodeType===1&&out.length<12){out.unshift(seg(el));' +
    "if(el.id||el===document.documentElement||unique(out.join(' > ')))break;el=el.parentElement;}" +
    "var q=out.join(' > ');while(q.length>" +
    MAX_LABEL +
    "&&out.length>1){out.shift();q='… > '+out.join(' > ');}return q.slice(-" +
    MAX_LABEL +
    ');}' +
    'function box(r){return {x:r.left,y:r.top,width:r.width,height:r.height};}' +
    'function post(kind,label,quote,rect,scroll){parent.postMessage({type:meta.type,nonce:meta.nonce,hash:meta.hash,kind:kind,label:label,quote:quote,rect:rect,scroll:scroll},"*");}' +
    'var drag=null;' +
    "document.addEventListener('mousedown',function(e){if(e.shiftKey){drag={x:e.clientX,y:e.clientY};e.preventDefault();}},true);" +
    "document.addEventListener('mouseup',function(e){if(!drag)return;var d=drag;drag=null;" +
    'var r={x:Math.min(d.x,e.clientX),y:Math.min(d.y,e.clientY),width:Math.abs(e.clientX-d.x),height:Math.abs(e.clientY-d.y)};' +
    "if(r.width>4&&r.height>4){post('area','','',r,{x:window.pageXOffset||0,y:window.pageYOffset||0});}},true);" +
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

/** Longest note (after trimming) a save accepts. Shown while typing; text is never clipped. */
export const ARTIFACT_NOTE_MAX_CHARS = MAX_NOTE

/** Length the limit is judged on: the text a save would keep. */
export const artifactNoteLength = (text: string) => text.trim().length

/** Pending notes per artifact id. Session-local; nothing persists or sends. */
export const $artifactNotes = atom<Record<string, ArtifactNote[]>>({})

/** One unsaved note editor: the picked target on one version plus its typed text. */
export interface ArtifactNoteDraft {
  key: string
  pick: ArtifactNotePick
  text: string
  versionHash: string
  versionNumber: number
}

export interface ArtifactNoteDraftState {
  /** versionHash → key of the draft the editor is open on for that version. */
  active: Record<string, string>
  drafts: Record<string, ArtifactNoteDraft>
}

/**
 * Unsaved drafts per artifact id, keyed by (version, target). Kept outside the
 * panel so picking another target, toggling notes mode, stepping versions or
 * reusing the pane for another artifact never drops typed text; re-picking a
 * target (or coming back to its version) reopens it. Session-local like notes.
 */
export const $artifactNoteDrafts = atom<Record<string, ArtifactNoteDraftState>>({})

// Bumped by every full wipe. An acknowledged stage that started before a wipe
// (gateway switch) must not edit the next backend's lists when it resolves.
let notesEpoch = 0

export const artifactNotesEpoch = () => notesEpoch

const draftKey = (versionHash: string, pick: ArtifactNotePick) => {
  if (pick.kind !== 'area') {
    return JSON.stringify([versionHash, pick.kind, pick.label, pick.quote])
  }

  const { height, width, x, y } = pick.rect
  return JSON.stringify([versionHash, pick.kind, x + (pick.scroll?.x ?? 0), y + (pick.scroll?.y ?? 0), width, height])
}

const draftStateFor = (artifactId: string): ArtifactNoteDraftState =>
  $artifactNoteDrafts.get()[artifactId] ?? { active: {}, drafts: {} }

function writeDraftState(artifactId: string, state: ArtifactNoteDraftState) {
  const next = { ...$artifactNoteDrafts.get() }

  if (Object.keys(state.drafts).length === 0) {
    delete next[artifactId]
  } else {
    next[artifactId] = state
  }

  $artifactNoteDrafts.set(next)
}

/** The draft the editor shows for this artifact version, if one is open. */
export function activeArtifactNoteDraft(
  all: Record<string, ArtifactNoteDraftState>,
  artifactId: string,
  versionHash: string
): ArtifactNoteDraft | null {
  const state = all[artifactId]
  const key = state?.active[versionHash]

  return (key && state.drafts[key]) || null
}

/** Open (or reopen) the draft for a picked target. Typed text for that target survives. */
export function openArtifactNoteDraft(
  artifactId: string,
  versionHash: string,
  versionNumber: number,
  pick: ArtifactNotePick
): ArtifactNoteDraft {
  const state = draftStateFor(artifactId)
  const key = draftKey(versionHash, pick)
  const drafts = { ...state.drafts }

  // The empty editor this pick replaces on the same version is not a draft worth keeping.
  const replaced = state.active[versionHash]

  if (replaced && replaced !== key && !drafts[replaced]?.text.trim()) {
    delete drafts[replaced]
  }

  const draft = drafts[key] ?? { key, pick, text: '', versionHash, versionNumber }
  drafts[key] = draft
  writeDraftState(artifactId, { active: { ...state.active, [versionHash]: key }, drafts })

  return draft
}

/** Point the editor back at an existing draft (resume from the unsaved list). */
export function resumeArtifactNoteDraft(artifactId: string, key: string) {
  const state = draftStateFor(artifactId)
  const draft = state.drafts[key]

  if (draft) {
    writeDraftState(artifactId, { ...state, active: { ...state.active, [draft.versionHash]: key } })
  }
}

/** Store typed text verbatim — over-limit text is kept so nothing is lost. */
export function setArtifactNoteDraftText(artifactId: string, key: string, text: string) {
  const state = draftStateFor(artifactId)
  const draft = state.drafts[key]

  if (draft && draft.text !== text) {
    writeDraftState(artifactId, { ...state, drafts: { ...state.drafts, [key]: { ...draft, text } } })
  }
}

/** Explicit discard (Cancel): forget the draft and close its editor. */
export function discardArtifactNoteDraft(artifactId: string, key: string) {
  const state = draftStateFor(artifactId)
  const draft = state.drafts[key]

  if (!draft) {
    return
  }

  const { [key]: _dropped, ...drafts } = state.drafts
  const active = { ...state.active }

  if (active[draft.versionHash] === key) {
    delete active[draft.versionHash]
  }

  writeDraftState(artifactId, { active, drafts })
}

export function addArtifactNote(input: Omit<ArtifactNote, 'id'>): ArtifactNote | null {
  const note = input.note.trim()

  // Refuse rather than clip: the editor shows the limit, and the draft stays put.
  if (!note || note.length > MAX_NOTE) {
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

/** Turn a draft into a pending note; the draft is dropped only when the note was added. */
export function saveArtifactNoteDraft(artifactId: string, key: string): ArtifactNote | null {
  const draft = draftStateFor(artifactId).drafts[key]

  if (!draft) {
    return null
  }

  const created = addArtifactNote({
    ...draft.pick,
    artifactId,
    note: draft.text,
    versionHash: draft.versionHash,
    versionNumber: draft.versionNumber
  })

  if (created) {
    discardArtifactNoteDraft(artifactId, key)
  }

  return created
}

export function removeArtifactNote(artifactId: string, id: string) {
  const all = $artifactNotes.get()
  const current = all[artifactId]

  if (!current) {
    return
  }

  const kept = current.filter(note => note.id !== id)
  const next = { ...all }

  if (kept.length) {
    next[artifactId] = kept
  } else {
    delete next[artifactId]
  }

  $artifactNotes.set(next)
}

export function clearArtifactNotes(artifactId: string) {
  const next = { ...$artifactNotes.get() }
  delete next[artifactId]
  $artifactNotes.set(next)
}

/**
 * Forget every note and draft. Called with the artifact registry wipe on a
 * gateway switch: artifact ids are `<session id>:<slug>`, and the next backend
 * can reuse a session id, so leftovers would surface under its artifacts.
 */
export function clearAllArtifactNoteState() {
  notesEpoch += 1
  $artifactNotes.set({})
  $artifactNoteDrafts.set({})
}

// Titles, selectors and quotes are page data, not user-authored edit instructions.
// Keep them on one line and escape their delimiters without changing the user's own note.
// Quotation alone does not stop the gateway from expanding inline context references.
const quotePageText = (value: string) =>
  JSON.stringify(value.replace(/[\u2028-\u202e\u2066-\u2069]/gu, ' ')).replaceAll('@', '\\u0040')

const describeTarget = (note: ArtifactNote): string => {
  const label = quotePageText(note.label).slice(1, -1).replaceAll('`', '\\u0060')

  if (note.kind === 'text') {
    return `text ${quotePageText(note.quote)}${label ? ` in \`${label}\`` : ''}`
  }

  if (note.kind === 'area') {
    const { height, width, x, y } = note.rect

    if (!note.scroll) {
      return `area ${width}×${height} at (${x}, ${y})`
    }

    const { x: sx, y: sy } = note.scroll

    return `area ${width}×${height} at page (${x + sx}, ${y + sy}) (viewport (${x}, ${y}), scrolled to (${sx}, ${sy}))`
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
