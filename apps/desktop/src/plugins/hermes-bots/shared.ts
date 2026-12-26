/**
 * The pieces every Bot Mode module needs and no single module can own: the
 * plugin id, the `PluginContext` `register()` captures, and the open
 * generation the bot-open and group-open click paths race on.
 *
 * The mutable ones live behind accessor pairs because an imported binding
 * cannot be reassigned — `register()` publishes the context once with
 * `setPluginCtx`, and every reader goes through `getPluginCtx()`.
 */

import { atom, type PluginContext } from '@hermes/plugin-sdk'

export const ID = 'hermes-bots'

/** Captured in register() so components can reach plugin storage. */
let pluginCtx: PluginContext | null = null

export function getPluginCtx(): PluginContext | null {
  return pluginCtx
}

export function setPluginCtx(ctx: PluginContext | null) {
  pluginCtx = ctx
}

/** Monotonic open generation. A bot open and a group open supersede each
 *  other, so both bump it and both compare against it — and they no longer
 *  live in the same module. */
let botOpenGeneration = 0

/** Cold open still in flight. Published after the fronted-tab miss and before
 *  source prep. Not chat ownership — never route or highlight from this key.
 *  The generation guards the clear: a superseded flight never releases its
 *  successor's mark. A bump (another open, a group, or Sessions) drops it. */
export const $pendingBotOpen = atom<null | { generation: number; key: string }>(null)

export function getBotOpenGeneration() {
  return botOpenGeneration
}

/** Invalidate every in-flight open; returns the generation that now owns it. */
export function bumpBotOpenGeneration() {
  $pendingBotOpen.set(null)

  return ++botOpenGeneration
}

/** Whether the Desktop renderer is served by Hermes' browser host (Webapp or gated dashboard). */
export function isBrowserHostedSession(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return false
  }

  const globals = window as Window & {
    __HERMES_AUTH_REQUIRED__?: boolean
    __HERMES_UI_SURFACE__?: string
    hermesDesktop?: unknown
  }

  return document.documentElement?.dataset?.hermesDesktopHost === 'browser' ||
    (!globals.hermesDesktop && (globals.__HERMES_AUTH_REQUIRED__ === true || globals.__HERMES_UI_SURFACE__ === 'webapp'))
}

/** A Webapp session pop-out pinned to a relayed saved gateway (`?win=secondary&connectionId=<id>`).
 *  It reaches only that gateway through the hub's /api/relay/<id>; work that sweeps every
 *  gateway (the bot relay, the group-chat mirror) stays with the opener tab. Native Electron
 *  secondary windows are not this window. */
export function isRelayedBrowserSecondaryWindow(): boolean {
  if (!isBrowserHostedSession()) {
    return false
  }

  const params = new URLSearchParams(window.location.search)
  const connectionId = params.get('connectionId')?.trim()

  return params.get('win') === 'secondary' && Boolean(connectionId && connectionId !== 'local')
}
