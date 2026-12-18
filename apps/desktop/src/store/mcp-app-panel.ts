import { atom, computed } from 'nanostores'

import {
  type ComposerAttachment,
  type ComposerAttachmentScope,
  createComposerAttachmentOccurrenceId,
  mainComposerScope
} from '@/store/composer'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'

/**
 * One MCP App view kept open BESIDE the chat (a layout-tree pane), bound to
 * the server, agent and chat it came from. The binding is its whole
 * authority: the view may offer context only while that exact chat is still
 * on screen under the same agent and gateway, and an offer reaches the
 * composer only as a chip the user adds, edits or removes. Nothing is sent
 * on the view's behalf.
 */
export interface McpAppPanelBinding {
  /** Gateway connection that owns the chat (null = the local/primary one). */
  connectionId: null | string
  /** Agent (profile) the gateway routes the view's calls to. */
  profile: string
  /** Gateway on screen when the view was opened; a switch away revokes it. */
  screenConnectionId: null | string
  /** Agent on screen when the view was opened; a switch away revokes it. */
  screenProfile: string
  resourceUri: string
  /** Runtime session id the gateway knows the view under. */
  sessionId: string
  /** Display name of the MCP server the view came from. */
  serverLabel: string
  /** Durable chat the view belongs to. */
  storedId: string
  viewToken: string
}

export interface McpAppContextOffer {
  text: string
  viewToken: string
}

/** Longest selection a view may offer (chars); more is cut with a marker. */
export const MCP_APP_CONTEXT_MAX_CHARS = 8000

export const $mcpAppPanel = atom<McpAppPanelBinding | null>(null)
export const $mcpAppContextOffer = atom<McpAppContextOffer | null>(null)

/** The panel as a 0/1-item list, the pane mirror's source. */
export const $mcpAppPanels = computed($mcpAppPanel, binding => (binding ? [binding] : []))

export interface ScreenOwner {
  connectionId: null | string
  profile: string
  storedId: null | string
}

export function screenOwner(): ScreenOwner {
  return {
    connectionId: $activeConnectionId.get(),
    profile: $activeGatewayProfile.get(),
    storedId: $selectedStoredSessionId.get()
  }
}

/** True only while the chat, agent and gateway on screen are the binding's own. */
export function mcpAppPanelHolds(binding: McpAppPanelBinding, owner: ScreenOwner = screenOwner()): boolean {
  return (
    Boolean(binding.storedId) &&
    owner.storedId === binding.storedId &&
    owner.profile === binding.screenProfile &&
    (owner.connectionId ?? null) === (binding.screenConnectionId ?? null)
  )
}

export function openMcpAppPanel(binding: McpAppPanelBinding): void {
  const current = $mcpAppPanel.get()

  if (current?.viewToken !== binding.viewToken) {
    $mcpAppContextOffer.set(null)
  }

  $mcpAppPanel.set(binding)
}

export function closeMcpAppPanel(): void {
  $mcpAppContextOffer.set(null)
  $mcpAppPanel.set(null)
}

/** A view asked to hand context to the chat. Held as an offer the user must
 *  accept; refused unless it comes from the open, still-authorized view. */
export function offerMcpAppContext(viewToken: string, text: string): boolean {
  const binding = $mcpAppPanel.get()
  const trimmed = text.trim()

  if (!binding || binding.viewToken !== viewToken || !trimmed || !mcpAppPanelHolds(binding)) {
    return false
  }

  const bounded =
    trimmed.length > MCP_APP_CONTEXT_MAX_CHARS ? `${trimmed.slice(0, MCP_APP_CONTEXT_MAX_CHARS)}\n…` : trimmed

  $mcpAppContextOffer.set({ text: bounded, viewToken })

  return true
}

export function dismissMcpAppContextOffer(): void {
  $mcpAppContextOffer.set(null)
}

export function mcpAppContextRefText(label: string, text: string): string {
  return `\`\`\`mcp-app ${label}\n${text.trim()}\n\`\`\``
}

/** The chip one view stages; one per view, re-staging replaces it. */
export function mcpAppContextAttachment(binding: McpAppPanelBinding, text: string): ComposerAttachment {
  return {
    detail: text.trim(),
    id: `context:${binding.viewToken}`,
    kind: 'context',
    label: binding.serverLabel,
    occurrenceId: createComposerAttachmentOccurrenceId(),
    refText: mcpAppContextRefText(binding.serverLabel, text)
  }
}

/** The user clicked Add on the pending offer: stage it as an editable chip in
 *  the bound chat's composer. Re-checks the binding at click time. */
export function acceptMcpAppContextOffer(scope: ComposerAttachmentScope = mainComposerScope): boolean {
  const binding = $mcpAppPanel.get()
  const offer = $mcpAppContextOffer.get()

  $mcpAppContextOffer.set(null)

  if (!binding || !offer || offer.viewToken !== binding.viewToken || !mcpAppPanelHolds(binding)) {
    return false
  }

  scope.add(mcpAppContextAttachment(binding, offer.text))

  return true
}

/** Close the panel the moment its chat, agent or gateway leaves the screen,
 *  so an old view can never reach the next chat. Call once from the root. */
export function watchMcpAppPanelAuthority(): () => void {
  const check = () => {
    const binding = $mcpAppPanel.get()

    if (binding && !mcpAppPanelHolds(binding)) {
      closeMcpAppPanel()
    }
  }

  const stops = [
    $selectedStoredSessionId.listen(check),
    $activeGatewayProfile.listen(check),
    $activeConnectionId.listen(check)
  ]

  return () => stops.forEach(stop => stop())
}
