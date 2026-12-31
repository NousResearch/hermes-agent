import type { KeyboardEvent, RefObject } from 'react'

import { comboFromEvent, IS_MAC } from '@/lib/keybinds/combo'
import { composerOwnedWinner, isComposerOwned } from '@/lib/keybinds/composer-owned'
import { keybindHandled } from '@/lib/keybinds/handled-keys'
import type { BusyInputMode } from '@/store/busy-input-mode'
import { $comboIndex } from '@/store/keybinds'

import { liveComposerDraft } from './composer-utils'

export const BUSY_SHORTCUTS: Record<string, BusyInputMode> = {
  'composer.queue': 'queue',
  'composer.steer': 'steer',
  'composer.interrupt': 'interrupt'
}

interface BusyShortcutTarget {
  busy: boolean
  composerControlsDisabled: boolean
  draftRef: RefObject<string>
  editorRef: RefObject<HTMLElement | null>
  queueDraft: () => void
  setComposerText: (text: string) => void
  submitDraftAs: (mode: 'interrupt' | 'steer') => void
}

/** The numpad's Enter and synthetic presses carry no `Enter` code. */
function comboOf(event: globalThis.KeyboardEvent): string {
  if (event.key !== 'Enter' || event.code === 'Enter') {
    return comboFromEvent(event) ?? ''
  }

  const { altKey, ctrlKey, key, metaKey, shiftKey } = event

  return comboFromEvent({ altKey, code: 'Enter', ctrlKey, key, metaKey, shiftKey } as globalThis.KeyboardEvent) ?? ''
}

/** The combo Settings records for `id`: these shortcuts record the keys they answer to.
 *  An AltGr character is handed on bare, so `captureStep` refuses it. */
export const captureCombo = (id: string, event: globalThis.KeyboardEvent) =>
  isComposerOwned(id) ? (typesWithAltGr(event) ? event.key : comboOf(event)) : comboFromEvent(event)

/** AltGr typing a character (or starting one with a dead key), which Windows reports as Ctrl+Alt.
 *  Where a real Ctrl+Alt chord arrives the same way, typing wins. macOS can report any Option press so. */
const typesWithAltGr = (event: globalThis.KeyboardEvent) =>
  !IS_MAC && event.getModifierState?.('AltGraph') && /^(?:.|Dead)$/su.test(event.key)

/** A held key sends once: the server may not have acknowledged the first press yet. */
const swallowed = (event: KeyboardEvent<HTMLElement>, target: BusyShortcutTarget) =>
  !target.busy || target.composerControlsDisabled || event.keyCode === 229 || event.repeat

/** Runs the Queue, Steer or Redirect shortcut this key is bound to. True when the key was consumed. */
export function handleBusyShortcut(event: KeyboardEvent<HTMLElement>, target: BusyShortcutTarget): boolean {
  const native = event.nativeEvent
  // Every Cmd/Ctrl+Enter form stays consumed, bound or not: it must never fall through to a plain send.
  const modEnter = event.key === 'Enter' && (event.metaKey || event.ctrlKey) && !event.shiftKey
  const combo = typesWithAltGr(native) ? '' : comboOf(native)
  const index = $comboIndex.get()
  const ids = index.get(combo) ?? []
  // Ctrl+Enter on macOS and Cmd/Ctrl+Alt+Enter queued before these keys could be changed. They still
  // do while nothing else claims them and Cmd/Ctrl+Enter itself still queues.
  const lookup = modEnter && !ids.length ? 'mod+enter' : combo
  const winner = keybindHandled(native) ? undefined : composerOwnedWinner(lookup, index.get(lookup) ?? [])
  const mode = winner && (lookup === combo || winner === 'composer.queue') ? BUSY_SHORTCUTS[winner] : undefined

  if (!mode && !modEnter) {
    return false
  }

  event.preventDefault()

  if (!mode || swallowed(event, target)) {
    return true
  }

  // As with plain Enter, source the just-typed content from the DOM so a
  // fast keypress cannot send a stale draft.
  const editorText = liveComposerDraft(target.editorRef.current, target.draftRef.current)

  if (editorText !== target.draftRef.current) {
    target.draftRef.current = editorText
    target.setComposerText(editorText)
  }

  if (mode === 'queue') {
    target.queueDraft()
  } else {
    target.submitDraftAs(mode)
  }

  return true
}
