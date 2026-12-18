/**
 * Which key sends a composer draft — a device-local keyboard preference, saved
 * next to the rebindable shortcuts (Keyboard Shortcuts, ⌘/Ctrl+/).
 *
 * - `enter` (default, unchanged): Enter sends, Shift+Enter adds a line,
 *   ⌘/Ctrl+Enter queues while a turn runs.
 * - `mod+enter`: Enter and Shift+Enter add a line, ⌘/Ctrl+Enter does what
 *   Enter does by default, ⌘/Ctrl+Shift+Enter queues while a turn runs.
 * - `none`: no key sends. Enter and Shift+Enter add a line; the Send button
 *   (click, or Space/Enter while it has focus) is the only way to send.
 *
 * The `storage` listener keeps every open window in step.
 */

import { atom } from 'nanostores'

import { persistStore } from '@/lib/persist-store'
import { persistString, storedString } from '@/lib/storage'

export type ComposerSendKey = 'enter' | 'mod+enter' | 'none'

export const COMPOSER_SEND_KEYS: readonly ComposerSendKey[] = ['enter', 'mod+enter', 'none']

const KEY = 'hermes.desktop.composerSendKey.v1'

const DEFAULT_SEND_KEY: ComposerSendKey = 'enter'

export function normalizeComposerSendKey(value: unknown): ComposerSendKey {
  return COMPOSER_SEND_KEYS.includes(value as ComposerSendKey) ? (value as ComposerSendKey) : DEFAULT_SEND_KEY
}

const readSendKey = (): ComposerSendKey =>
  typeof window === 'undefined' ? DEFAULT_SEND_KEY : normalizeComposerSendKey(storedString(KEY))

export const $composerSendKey = atom<ComposerSendKey>(readSendKey())

export function setComposerSendKey(value: ComposerSendKey): void {
  $composerSendKey.set(normalizeComposerSendKey(value))
}

if (typeof window !== 'undefined') {
  persistStore($composerSendKey, (value, options) => persistString(KEY, value, options), DEFAULT_SEND_KEY)

  window.addEventListener('storage', event => {
    if (event.key === KEY) {
      $composerSendKey.set(readSendKey())
    }
  })
}
