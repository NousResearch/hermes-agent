import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { agentMachine } from '@/app/agent-settings/landing'
import { requestComposerFocus, requestComposerInsertAcked } from '@/app/chat/composer/focus'
import { listTileSessionRow } from '@/app/chat/session-tile-actions'
import { newSessionSplitTarget } from '@/app/chat/sidebar/simplified-new-session-model'
import { type AskHermesCopy, useAskHermesCopy } from '@/app/command-palette/ask-hermes-copy'
import { useRouteOverlayActive } from '@/app/hooks/use-route-overlay-active'
import { useActiveRouteConnectionId } from '@/app/shell/approval-owner'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import { translateNow } from '@/i18n'
import { textPart } from '@/lib/chat-messages'
import { writeClipboardText } from '@/lib/clipboard'
import { $hermesQuestions, askHermes, type AskOwner, type HermesQuestion } from '@/store/ask-hermes'
import { requestComposerDraftSync, stashSessionDraft } from '@/store/composer'
import { dismissNotification, notify, notifyError } from '@/store/notifications'
import { $gatewayState, $sessions } from '@/store/session'
import { $sessionStates, sessionTileDelegate } from '@/store/session-states'

import type { useSessionActions } from '../../session/hooks/use-session-actions'

import { holdOldChats } from './hold-old-chats'

type OpenNewSessionTile = ReturnType<typeof useSessionActions>['openNewSessionTile']

type OpenAskedChat = (owner: AskOwner) => ReturnType<OpenNewSessionTile>

const WAITING_NOTICE = 'ask-hermes-waiting'

/** A message that starts with a slash runs as a command, here or in the gateway. The row offered a
 *  question, so such text goes in quotes. */
const asQuestion = (text: string) => (text.startsWith('/') ? `“${text}”` : text)

const copyDraft = (text: string) =>
  writeClipboardText(text).catch(error =>
    notifyError(error, translateNow('common.copyFailed'), {
      action: { label: translateNow('common.retry'), onClick: () => void copyDraft(text) }
    })
  )

/** Opens the chat as its own tab and leaves the text in its message box. The chat's composer may be mounted
 *  already or not yet: saved first, the text is what either one shows. */
async function runUnsent({ owner, text }: HermesQuestion, open: OpenAskedChat, copy: AskHermesCopy): Promise<void> {
  const chat = await open(owner)

  if (!chat) {
    // No retry here: it would leave the page the person may be typing on by now.
    notify({
      action: { label: translateNow('common.copy'), onClick: () => void copyDraft(text) },
      kind: 'warning',
      message: copy.notOpened
    })

    return
  }

  const target = `tile:${chat.storedSessionId}` as const
  stashSessionDraft(chat.storedSessionId, text, [])
  requestComposerDraftSync('reload', target)
  requestComposerFocus(target)
}

/** Opens the chat as its own tab, so neither the chat on screen nor an unsent draft is touched, and
 *  sends to exactly that chat. */
async function run(question: HermesQuestion, open: OpenAskedChat, copy: AskHermesCopy): Promise<void> {
  const { owner } = question

  if (question.unsent) {
    return runUnsent(question, open, copy)
  }

  const text = asQuestion(question.text)
  const chat = await open(owner)
  const delegate = sessionTileDelegate()

  if (!chat || !delegate) {
    // The chat's own error says why; this keeps the words.
    notify({
      action: { label: translateNow('common.retry'), onClick: () => askHermes(question.text, owner) },
      kind: 'warning',
      message: copy.notSent,
      persistent: true,
      title: copy.row(question.text)
    })

    return
  }

  const { runtimeId, storedSessionId } = chat
  const state = $sessionStates.get()[runtimeId]
  const messageId = `user-${runtimeId}`

  listTileSessionRow({
    cwd: state?.cwd,
    model: state?.model,
    preview: text,
    runtimeId,
    sessions: $sessions.get(),
    storedSessionId
  })
  delegate.updateSession(runtimeId, current => ({
    ...current,
    awaitingResponse: true,
    busy: true,
    messages: [
      ...current.messages,
      { id: messageId, parts: [textPart(text)], role: 'user', timestamp: Date.now() / 1000 }
    ],
    turnStartedAt: current.turnStartedAt ?? Date.now()
  }))

  try {
    await delegate.submitToSession(runtimeId, text)
  } catch (error) {
    delegate.updateSession(runtimeId, current => ({
      ...current,
      awaitingResponse: false,
      busy: false,
      messages: current.messages.filter(message => message.id !== messageId),
      turnStartedAt: null
    }))

    if (!(await requestComposerInsertAcked(text, { target: `tile:${storedSessionId}` }))) {
      stashSessionDraft(storedSessionId, text, [])
    }

    notifyError(error, copy.keptInChat, { askHermes: false })
  }
}

/** Sends the questions asked from a search box. One for the machine this window is on waits until that
 *  connection is open; opening a chat on another machine connects to it by itself. Each is taken off the
 *  list before it is sent, so it goes once. `showChats` leaves Settings, or another page that covers the
 *  chats, for the one being opened. */
export function useAskHermesRun(openNewSessionTile: OpenNewSessionTile, showChats: () => void): void {
  const covered = useRouteOverlayActive()
  const copy = useAskHermesCopy()
  const questions = useStore($hermesQuestions)
  const connected = useStore($gatewayState) === 'open'
  const windowMachine = agentMachine(useActiveRouteConnectionId())
  const waited = useRef(new WeakSet<HermesQuestion>())

  useEffect(() => {
    // An unsent one is offered only while connected, and must not open a chat on its own later.
    const waits = ({ owner, unsent }: HermesQuestion) =>
      !unsent &&
      !connected && (owner.connectionId === null || agentMachine(owner.connectionId) === windowMachine)

    const waiting = questions.filter(waits)
    const ready = questions.filter(question => !waits(question))

    if (waiting.length) {
      notify({
        durationMs: 0,
        id: WAITING_NOTICE,
        kind: 'info',
        message: copy.waiting,
        persistent: true,
        title: copy.row(waiting[waiting.length - 1]!.text)
      })
    } else {
      dismissNotification(WAITING_NOTICE)
    }

    for (const question of waiting) {
      waited.current.add(question)
    }

    if (!ready.length) {
      return
    }

    // One that waited for the connection opens long after its Enter: the person may be typing elsewhere by now.
    const release = ready.some(question => !waited.current.has(question)) ? holdOldChats() : undefined

    const open: OpenAskedChat = async owner => {
      setWorkspaceScope('sessions')

      try {
        const chat = await openNewSessionTile('center', { listed: false, ...newSessionSplitTarget(owner) })
        release?.(chat && `tile:${chat.storedSessionId}`)

        return chat
      } catch (error) {
        release?.()
        throw error
      }
    }

    $hermesQuestions.set(waiting)

    if (covered) {
      showChats()
    }

    for (const question of ready) {
      void run(question, open, copy)
    }
  }, [connected, copy, covered, openNewSessionTile, questions, showChats, windowMachine])
}
