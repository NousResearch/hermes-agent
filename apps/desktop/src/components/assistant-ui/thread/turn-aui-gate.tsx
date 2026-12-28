import { type AssistantClient, AuiProvider, useAui } from '@assistant-ui/react'
import { type ReactNode, useLayoutEffect, useMemo, useRef } from 'react'

type Listener = () => void

interface ThreadPartLike {
  readonly argsText?: unknown
  readonly isError?: unknown
  readonly result?: unknown
  readonly status?: unknown
  readonly text?: unknown
  readonly toolCallId?: unknown
  readonly type?: string
}

interface ThreadMetadataLike {
  readonly custom?: Record<string, unknown>
  readonly steps?: readonly unknown[]
  readonly unstable_annotations?: readonly unknown[]
  readonly unstable_data?: readonly unknown[]
  readonly unstable_state?: unknown
}

function sameFlatArray(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) {
    return true
  }

  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
    return false
  }

  for (let i = 0; i < a.length; i += 1) {
    if (!Object.is(a[i], b[i])) {
      return false
    }
  }

  return true
}

function sameShallowRecord(a: Record<string, unknown> | undefined, b: Record<string, unknown> | undefined): boolean {
  if (a === b) {
    return true
  }

  if (!a || !b) {
    return false
  }

  const keysA = Object.keys(a)
  const keysB = Object.keys(b)

  if (keysA.length !== keysB.length) {
    return false
  }

  for (const key of keysA) {
    if (!Object.prototype.hasOwnProperty.call(b, key) || !sameFlatArray(a[key], b[key])) {
      return false
    }
  }

  return true
}

function sameMetadata(prevRaw: unknown, nextRaw: unknown): boolean {
  if (prevRaw === nextRaw) {
    return true
  }

  const prev = prevRaw as ThreadMetadataLike | undefined
  const next = nextRaw as ThreadMetadataLike | undefined

  if (!prev || !next) {
    return false
  }

  return (
    Object.is(prev.unstable_state, next.unstable_state) &&
    sameFlatArray(prev.unstable_annotations, next.unstable_annotations) &&
    sameFlatArray(prev.unstable_data, next.unstable_data) &&
    sameFlatArray(prev.steps, next.steps) &&
    sameShallowRecord(prev.custom, next.custom)
  )
}

function sameSettledPart(prevRaw: unknown, nextRaw: unknown): boolean {
  if (prevRaw === nextRaw) {
    return true
  }

  const prev = prevRaw as ThreadPartLike | undefined
  const next = nextRaw as ThreadPartLike | undefined

  if (!prev || !next || prev.type !== next.type) {
    return false
  }

  if (prev.type === 'text' || prev.type === 'reasoning') {
    return prev.text === next.text
  }

  if (prev.type === 'tool-call') {
    return (
      prev.toolCallId === next.toolCallId &&
      prev.argsText === next.argsText &&
      Object.is(prev.result, next.result) &&
      prev.isError === next.isError &&
      Object.is(prev.status, next.status)
    )
  }

  return false
}

interface ThreadMessageLike {
  readonly content?: unknown
  readonly id: string
  readonly metadata?: unknown
  readonly role?: string
  readonly status?: { readonly type?: string }
}

interface ThreadSnapshot {
  readonly isDisabled: boolean
  readonly isRunning: boolean
  readonly messages: readonly ThreadMessageLike[]
}

interface TurnGateEntry {
  ids: readonly string[]
  readonly listeners: Set<Listener>
  /** A notification was withheld because the thread no longer held any of `ids`. */
  missed: boolean
}

interface ThreadDispatcher {
  attach(entry: TurnGateEntry, listener: Listener): () => void
  updateIds(entry: TurnGateEntry, nextIds: readonly string[]): void
}

const NOOP = () => {}
const TAP_EFFECTS_SYMBOL_DESC = 'assistant-ui.store.useEffects'

const dispatchers = new WeakMap<object, ThreadDispatcher>()

function readThreadSnapshot(aui: AssistantClient): ThreadSnapshot | null {
  try {
    const state = aui.thread().getState() as unknown as Partial<ThreadSnapshot> | undefined

    if (!state || !Array.isArray(state.messages)) {
      return null
    }

    return {
      isDisabled: Boolean(state.isDisabled),
      isRunning: Boolean(state.isRunning),
      messages: state.messages
    }
  } catch {
    return null
  }
}

function isSameRunningAssistantTail(prevTail: ThreadMessageLike, nextTail: ThreadMessageLike): boolean {
  return (
    prevTail.id === nextTail.id &&
    prevTail.role === 'assistant' &&
    nextTail.role === 'assistant' &&
    prevTail.status?.type === 'running' &&
    nextTail.status?.type === 'running' &&
    sameMetadata(prevTail.metadata, nextTail.metadata)
  )
}

function isTailTextOrReasoningPart(
  prevPart: ThreadPartLike | undefined,
  nextPart: ThreadPartLike | undefined
): boolean {
  return Boolean(
    prevPart &&
    nextPart &&
    prevPart.type === nextPart.type &&
    (nextPart.type === 'text' || nextPart.type === 'reasoning')
  )
}

function hasOnlyTailTextPartDelta(prevContent: unknown, nextContent: unknown): boolean {
  if (!Array.isArray(prevContent) || !Array.isArray(nextContent)) {
    return false
  }

  const partCount = nextContent.length

  if (partCount === 0 || prevContent.length !== partCount) {
    return false
  }

  for (let i = 0; i < partCount - 1; i += 1) {
    if (!sameSettledPart(prevContent[i], nextContent[i])) {
      return false
    }
  }

  return isTailTextOrReasoningPart(
    prevContent[partCount - 1] as ThreadPartLike | undefined,
    nextContent[partCount - 1] as ThreadPartLike | undefined
  )
}

function hasUnchangedPrefix(
  prev: readonly ThreadMessageLike[],
  next: readonly ThreadMessageLike[],
  count: number
): boolean {
  for (let i = 0; i < count; i += 1) {
    if (prev[i] !== next[i]) {
      return false
    }
  }

  return true
}

function isPureTailTextDelta(prev: ThreadSnapshot | null, next: ThreadSnapshot | null): string | null {
  // Same array identity means a non-transcript update (e.g. composer.beginEdit(),
  // capabilities, attachments): always broadcast to every turn.
  if (
    !prev ||
    !next ||
    prev.messages === next.messages ||
    prev.isRunning !== next.isRunning ||
    prev.isDisabled !== next.isDisabled
  ) {
    return null
  }

  const len = next.messages.length

  if (len < 2 || prev.messages.length !== len) {
    return null
  }

  const prevTail = prev.messages[len - 1]!
  const nextTail = next.messages[len - 1]!

  if (
    !isSameRunningAssistantTail(prevTail, nextTail) ||
    !hasOnlyTailTextPartDelta(prevTail.content, nextTail.content)
  ) {
    return null
  }

  return hasUnchangedPrefix(prev.messages, next.messages, len - 1) ? nextTail.id : null
}

function getDispatcher(parent: AssistantClient): ThreadDispatcher {
  const existing = dispatchers.get(parent as unknown as object)

  if (existing) {
    return existing
  }

  const activeEntries = new Set<TurnGateEntry>()
  const byMessageId = new Map<string, Set<TurnGateEntry>>()
  let unsubscribeParent: (() => void) | null = null
  let lastSnapshot: ThreadSnapshot | null = null

  const indexEntry = (entry: TurnGateEntry, ids: readonly string[]) => {
    for (const id of ids) {
      let bucket = byMessageId.get(id)

      if (!bucket) {
        bucket = new Set()
        byMessageId.set(id, bucket)
      }

      bucket.add(entry)
    }
  }

  const unindexEntry = (entry: TurnGateEntry, ids: readonly string[]) => {
    for (const id of ids) {
      const bucket = byMessageId.get(id)

      if (!bucket) {
        continue
      }

      bucket.delete(entry)

      if (bucket.size === 0) {
        byMessageId.delete(id)
      }
    }
  }

  const notifyEntry = (entry: TurnGateEntry) => {
    for (const listener of entry.listeners) {
      listener()
    }
  }

  const onParentNotify = () => {
    const nextSnapshot = readThreadSnapshot(parent)
    const tailId = isPureTailTextDelta(lastSnapshot, nextSnapshot)
    lastSnapshot = nextSnapshot

    if (tailId !== null) {
      const targets = byMessageId.get(tailId)

      if (targets) {
        for (const entry of targets) {
          notifyEntry(entry)
        }
      }

      return
    }

    // A chat switch replaces the whole transcript while the old turns are still mounted. Every
    // selector under such a turn looks up a message that is gone, throws, and is caught again:
    // thousands of errors for turns React is about to unmount. If a turn does survive (its message
    // got a new id), `updateIds` delivers what it missed.
    const present = nextSnapshot && new Set(nextSnapshot.messages.map(message => message.id))

    for (const entry of activeEntries) {
      entry.missed = Boolean(present && entry.ids.length > 0 && !entry.ids.some(id => present.has(id)))

      if (!entry.missed) {
        notifyEntry(entry)
      }
    }
  }

  const ensureSubscribed = () => {
    if (unsubscribeParent === null) {
      lastSnapshot = readThreadSnapshot(parent)
      unsubscribeParent = parent.subscribe(onParentNotify)
    }
  }

  const maybeUnsubscribe = () => {
    if (activeEntries.size === 0 && unsubscribeParent !== null) {
      unsubscribeParent()
      unsubscribeParent = null
      lastSnapshot = null
    }
  }

  const dispatcher: ThreadDispatcher = {
    attach(entry, listener) {
      const wasEmpty = entry.listeners.size === 0
      entry.listeners.add(listener)

      if (wasEmpty) {
        activeEntries.add(entry)
        indexEntry(entry, entry.ids)
        ensureSubscribed()
      }

      return () => {
        entry.listeners.delete(listener)

        if (entry.listeners.size === 0) {
          activeEntries.delete(entry)
          unindexEntry(entry, entry.ids)
          maybeUnsubscribe()
        }
      }
    },
    updateIds(entry, nextIds) {
      if (entry.ids === nextIds) {
        return
      }

      if (entry.listeners.size > 0) {
        unindexEntry(entry, entry.ids)
        indexEntry(entry, nextIds)
      }

      entry.ids = nextIds

      if (entry.missed) {
        entry.missed = false
        notifyEntry(entry)
      }
    }
  }

  dispatchers.set(parent as unknown as object, dispatcher)

  return dispatcher
}

function findTapEffectsSymbol(client: object): symbol | null {
  let current: object | null = client

  while (current && current !== Object.prototype) {
    for (const sym of Object.getOwnPropertySymbols(current)) {
      if (sym.description === TAP_EFFECTS_SYMBOL_DESC) {
        return sym
      }
    }

    current = Object.getPrototypeOf(current) as object | null
  }

  return null
}

function createGatedClient(parent: AssistantClient, subscribe: (listener: Listener) => () => void): AssistantClient {
  const gated = Object.create(parent as unknown as object) as Record<PropertyKey, unknown>
  gated.subscribe = subscribe

  // Do not re-run the parent AuiProvider's tap-host effects callback when
  // installing this wrapper inside AuiProvider.
  const tapEffectsSymbol = findTapEffectsSymbol(parent as unknown as object)

  if (tapEffectsSymbol) {
    gated[tapEffectsSymbol] = NOOP
  }

  return gated as unknown as AssistantClient
}

interface SettledTurnAuiGateProps {
  children: ReactNode
  ids: readonly string[]
}

/**
 * Isolates a mounted transcript turn from `@assistant-ui/store` fan-out during
 * pure tail-message streaming deltas. All turns share one parent subscription;
 * when a notification only updates the running assistant's last text/reasoning
 * part without changing any prior message reference, only the turn owning that
 * tail message is notified. Every other notification (edits, new messages,
 * settlement, status/capability/metadata changes) broadcasts to every turn the
 * thread still holds.
 */
export function SettledTurnAuiGate({ children, ids }: SettledTurnAuiGateProps) {
  const parent = useAui()
  const entryRef = useRef<TurnGateEntry | null>(null)

  if (entryRef.current === null) {
    entryRef.current = { ids, listeners: new Set(), missed: false }
  }

  const gated = useMemo(() => {
    const dispatcher = getDispatcher(parent)
    const entry = entryRef.current!

    return createGatedClient(parent, listener => dispatcher.attach(entry, listener))
  }, [parent])

  useLayoutEffect(() => {
    getDispatcher(parent).updateIds(entryRef.current!, ids)
  }, [parent, ids])

  return <AuiProvider value={gated}>{children}</AuiProvider>
}
