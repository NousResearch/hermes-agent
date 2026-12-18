import { atom } from 'nanostores'

import { registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'

/**
 * Temporary chats are offered where a chat is created, but Hermes itself keeps every chat. A chat
 * is only ever called temporary when an installed provider (a plugin's Desktop half) registers a
 * `chat.temporaryChatProvider` data contribution and then reports the chat it opened. With no
 * provider the new-chat entry explains that and points at the plugin catalog; nothing is labelled.
 */
export const TEMPORARY_CHAT_PROVIDER_AREA = 'chat.temporaryChatProvider'

export interface TemporaryChatRoute {
  connectionId: null | string
  profile: string
}

/** Payload of a `chat.temporaryChatProvider` data contribution. Every string is shown verbatim
 *  before the user starts the chat, so it must describe what the provider really does. */
export interface TemporaryChatProviderContribution {
  /** The provider's own name, e.g. the plugin title. */
  label: string
  /** What Hermes and the provider still keep (and for how long) for a chat started this way. */
  retention: string
  /** Restrictions the provider applies to the whole host while such a chat is open, if any. */
  restrictions?: string
  /** Open a temporary chat for this agent. Resolve with its stored session id (core labels that
   *  chat) or `null` when the provider declined; throw to show the error in the dialog. */
  start: (route: TemporaryChatRoute) => Promise<null | string> | null | string
  /** Move a temporary chat into searchable history. Core asks the user to confirm first and drops
   *  the label once this resolves. Omit when the provider has no save path. */
  save?: (storedSessionId: string) => Promise<void> | void
}

export interface TemporaryChatProvider extends TemporaryChatProviderContribution {
  /** `<source>:<id>` of the registering contribution: what a label points back to. */
  key: string
}

function isProvider(data: unknown): data is TemporaryChatProviderContribution {
  const d = data as Partial<TemporaryChatProviderContribution> | undefined

  return Boolean(
    d &&
    typeof d.label === 'string' &&
    d.label.trim() &&
    typeof d.retention === 'string' &&
    d.retention.trim() &&
    typeof d.start === 'function'
  )
}

/** Installed providers, in registry order. React callers pass their `useContributions` snapshot. */
export function temporaryChatProviders(
  contributions: readonly Contribution[] = registry.getArea(TEMPORARY_CHAT_PROVIDER_AREA)
): TemporaryChatProvider[] {
  return contributions.flatMap(c =>
    isProvider(c.data)
      ? [{ ...(c.data as TemporaryChatProviderContribution), key: `${c.source ?? 'core'}:${c.id}` }]
      : []
  )
}

/** Stored session id → key of the provider that opened it. In-memory on purpose: the label lives
 *  only as long as this window knows the provider vouched for the chat. */
export const $temporaryChats = atom<Readonly<Record<string, string>>>({})

export function markTemporaryChat(storedSessionId: string, providerKey: string): void {
  if (storedSessionId) {
    $temporaryChats.set({ ...$temporaryChats.get(), [storedSessionId]: providerKey })
  }
}

export function clearTemporaryChat(storedSessionId: string): void {
  if (storedSessionId in $temporaryChats.get()) {
    const next = { ...$temporaryChats.get() }
    delete next[storedSessionId]
    $temporaryChats.set(next)
  }
}

/** The provider vouching for this chat, or null. A mark whose provider is gone (plugin disabled or
 *  uninstalled) labels nothing: Hermes never calls a chat temporary on its own. */
export function temporaryChatProviderFor(
  marks: Readonly<Record<string, string>>,
  providers: readonly TemporaryChatProvider[],
  storedSessionId: null | string | undefined
): null | TemporaryChatProvider {
  const key = storedSessionId ? marks[storedSessionId] : undefined

  return key ? (providers.find(p => p.key === key) ?? null) : null
}

/** Which agent the New temporary chat dialog is open for (null = closed). */
export const $temporaryChatRequest = atom<(TemporaryChatRoute & { agentLabel: string }) | null>(null)

export function openTemporaryChatDialog(request: TemporaryChatRoute & { agentLabel: string }): void {
  $temporaryChatRequest.set({ ...request })
}

export function closeTemporaryChatDialog(): void {
  $temporaryChatRequest.set(null)
}
