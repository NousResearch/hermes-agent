import { EMPTY_PROMPT_SUGGESTION, type PromptSuggestionTrack } from '@hermes/shared/prompt-suggestion'
import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { type KeyboardEvent, type RefObject, useLayoutEffect, useRef } from 'react'

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { $composerAutopredict } from '@/store/composer-autopredict'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import type { sessionPromptSuggestionTrack } from '@/store/prompt-suggestion'
import { $activeSessionId, $connection, $gatewayState, $selectedStoredSessionId } from '@/store/session'
import { $focusedSessionIsTile } from '@/store/session-focus'
import { $focusedSessionState } from '@/store/session-states'

import {
  $predictionBatch,
  $predictionSelection,
  bindPredictionReceiver,
  invalidatePredictions,
  nextPrediction,
  predictionChoices
} from '../predictions'
import { caretOffsetInEditor, composerPlainText } from '../rich-editor'
import { useComposerScope } from '../scope'
import { useComposerVisible } from '../visibility'

// Follow the focused chat's owner, not the profile hosting a multiplexed socket.
// Ignore window geometry and transcript churn; invalidate even an A → B → A switch.
const $routeKey = computed(
  [
    $activeSessionId,
    $selectedStoredSessionId,
    $focusedSessionIsTile,
    $focusedAgentOwner,
    $focusedSessionState,
    $connection,
    $gatewayState
  ],
  (active, stored, tile, owner, state, connection, gateway) => {
    const id = connection?.connectionId || (connection?.mode === 'local' ? 'local' : null)
    if (
      !active ||
      !stored ||
      tile ||
      !owner ||
      !connection ||
      owner.connectionId !== id ||
      (state?.storedSessionId ?? active) !== stored
    ) {
      return null
    }
    const endpoint = [connection.mode, connection.baseUrl, connection.wsUrl, gateway]
    return JSON.stringify([active, stored, owner.profile, id, endpoint])
  }
)
const $route = computed([$routeKey, $gatewayActivationEpoch, $composerAutopredict], (key, epoch, enabled) =>
  key && enabled ? { key, epoch } : null
)

export function predictionTurnReady(track: PromptSuggestionTrack) {
  return track === EMPTY_PROMPT_SUGGESTION || (track.turnDone && !track.dismissed)
}

interface CycleInputs {
  composingRef: RefObject<boolean>
  draftRef: RefObject<string>
  paintDraft: (text: string, focus: boolean) => void
  track: ReturnType<typeof sessionPromptSuggestionTrack>
  turnId: string | null
}

interface Options extends CycleInputs {
  editorRef: RefObject<HTMLDivElement | null>
  enabled: boolean
  sessionId: string | null | undefined
}

interface Fill {
  node: ChildNode | null
  text: string
}

/** Ownership lasts for one editor, route and turn. The exact DOM node matters: a restored
 * draft or a person typing the same words must never be mistaken for an accepted fill. */
function connect(editor: HTMLElement, sessionId: string, inputs: CycleInputs) {
  const { composingRef, draftRef, paintDraft, track, turnId } = inputs
  const route = $route.get()
  let held: Fill | null = null
  let pending: Fill | null = null
  const ready = () =>
    route &&
    route === $route.get() &&
    track.get().turnId === turnId &&
    predictionTurnReady(track.get()) &&
    !composingRef.current &&
    editor.isConnected &&
    !isElementInHiddenPane(editor) &&
    !editor.querySelector('[data-ref-text]')
  const matches = (fill: Fill) =>
    fill.node === editor.firstChild && fill.text === draftRef.current && fill.text === composerPlainText(editor)
  const choices = () => {
    const state = track.get()
    return predictionChoices(state.dismissed ? null : state.text, $predictionBatch.get()?.suggestions ?? [])
  }
  const release = () => {
    held = null
    pending = null
    $predictionSelection.set(null)
  }
  const accept = (text: string) => {
    const fill = { node: editor.firstChild, text }
    const items = choices()
    const index = items.indexOf(text)
    if (!ready() || !matches(fill) || index < 0) {
      release()
      return
    }
    held = fill
    const native = text === track.get().text
    $predictionSelection.set(items.length > 1 ? { sessionId, text, index, total: items.length, native } : null)
  }

  const unbind = bindPredictionReceiver({
    accepts: payload => {
      const owner = $focusedAgentOwner.get()
      return Boolean(
        ready() &&
        owner &&
        payload.profile === owner.profile &&
        payload.connectionId === owner.connectionId &&
        (payload.sessionId === sessionId || payload.sessionId === $selectedStoredSessionId.get())
      )
    },
    neighbor: (text, reverse) =>
      ready() && !draftRef.current && !composerPlainText(editor) && $predictionBatch.get()?.suggestions.includes(text)
        ? nextPrediction(choices(), text, reverse)
        : null,
    didWrite: (surface, text) => {
      if (surface === editor && ready() && $predictionBatch.get()) {
        pending = { text, node: editor.firstChild }
      }
    },
    confirm: text => {
      if (pending && text === pending.text && matches(pending)) {
        accept(text)
      }
      pending = null
    }
  })
  // Whichever provider finishes second may join an untouched fill. A replacement publication
  // is different: don't silently hand an existing draft to a new owner.
  const update = () => {
    if (held && matches(held)) {
      accept(held.text)
    } else {
      release()
    }
  }
  // A start and completion can be batched into one render, even without a new turn id.
  const untrack = track.listen(state => {
    if (!state.turnDone) {
      invalidatePredictions()
      release()
    } else {
      update()
    }
  })
  const unsubscribe = $predictionBatch.listen((next, previous) => {
    if (next && !previous) {
      update()
    } else {
      release()
    }
  })
  const cancel = ['beforeinput', 'input', 'compositionstart', 'pointerdown', 'paste', 'drop', 'blur']
  for (const name of cancel) {
    editor.addEventListener(name, release)
  }

  function consume(event: KeyboardEvent<HTMLDivElement>) {
    if (!held || event.key === 'Shift') {
      return false
    }
    const caret = editor.ownerDocument.getSelection()
    const escape = event.key === 'Escape' && !event.shiftKey
    const next = nextPrediction(choices(), held.text, event.shiftKey)
    if (
      (!escape && event.key !== 'Tab') ||
      !next ||
      !ready() ||
      !matches(held) ||
      editor !== editor.ownerDocument.activeElement ||
      !caret?.isCollapsed ||
      !editor.contains(caret.anchorNode) ||
      caretOffsetInEditor(editor) !== held.text.length
    ) {
      release()
      return false
    }
    event.preventDefault()
    event.stopPropagation()
    if (escape) {
      release()
      paintDraft('', false)
    } else {
      paintDraft(next, false)
      accept(next)
    }
    return true
  }

  function dispose() {
    for (const name of cancel) {
      editor.removeEventListener(name, release)
    }
    unsubscribe()
    untrack()
    unbind()
  }
  return { accept, consume, dispose, ready, release }
}

export function usePredictionCycle(options: Options) {
  const { composingRef, draftRef, editorRef, enabled, paintDraft, sessionId, track, turnId } = options
  const route = useStore($route)
  const visible = useComposerVisible()
  const { target } = useComposerScope()
  const eligible = enabled && visible && target === 'main' && route && sessionId === $activeSessionId.get()
  const batch = useStore($predictionBatch)
  const selection = useStore($predictionSelection)
  const link = useRef<ReturnType<typeof connect> | null>(null)

  useLayoutEffect(() => {
    const editor = editorRef.current
    if (!eligible || !editor || !sessionId) {
      return
    }
    link.current = connect(editor, sessionId, { composingRef, draftRef, paintDraft, track, turnId })
    return () => {
      link.current?.dispose()
      link.current = null
    }
  }, [eligible, route, sessionId, turnId, track, editorRef, composingRef, draftRef, paintDraft])

  return {
    accept: (text: string) => link.current?.accept(text),
    consume: (event: KeyboardEvent<HTMLDivElement>) => link.current?.consume(event),
    release: () => link.current?.release(),
    cycling: Boolean(eligible && selection?.sessionId === sessionId),
    fallback: eligible ? (batch?.suggestions[0] ?? null) : null,
    stillOffered: () => link.current?.ready() && batch === $predictionBatch.get(),
    dismiss: () => {
      if (eligible && batch === $predictionBatch.get()) {
        invalidatePredictions()
      }
    }
  }
}
