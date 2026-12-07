import { atom, type ReadableAtom } from 'nanostores'

import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import { type BrowserHostGlobals } from '@/lib/platform'

const TERMINAL_ONLY_LAYOUT_IDS = new Set(['terminal-deck'])

/**
 * Whether the embedded host terminal is available in this window.
 *
 * Nous Portal (Hermes Cloud) instances disable host shells both via the
 * server-injected bootstrap flag (`HERMES_HOSTING=nous_cloud` ->
 * `window.__HERMES_HOST_TERMINAL__ = false`) and via the hosted origin
 * (`*.agents.nousresearch.com` / `*.agents.staging-nousresearch.com`).
 * Native Desktop, SSH gateways, and self-hosted Webapp instances — even when
 * running the Redesigned UI (`$portalShell`) — keep full terminal access.
 */
export function isTerminalAvailable(): boolean {
  if (typeof window === 'undefined') {
    return true
  }

  const globals = window as Window & BrowserHostGlobals

  return globals.__HERMES_HOST_TERMINAL__ !== false && !servedByHermesCloud()
}

export function isLayoutAvailable(id: string): boolean {
  return isTerminalAvailable() || !TERMINAL_ONLY_LAYOUT_IDS.has(id)
}

const $terminalAvailableState = atom(isTerminalAvailable())

export const $terminalAvailable: ReadableAtom<boolean> = $terminalAvailableState

export function syncTerminalAvailability(): void {
  $terminalAvailableState.set(isTerminalAvailable())
}
