import { type KeyboardEvent, type MouseEvent, useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { openSession, openSessionIntentFromModifiers } from '@/app/open-session'
import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { $gatewayState, requestSessionResume } from '@/store/session'

import { fetchRelatedGoals, type RelatedChat, relatedChatOwnerRoute, type RelatedGoal } from './related-chats'

/** Tracked goals linking the chat on screen, re-read when it changes, when the window regains focus
 *  (links are added from `hermes goals link` in another process) and when the gateway reconnects (a
 *  read that failed while it was down must not leave the links missing). A stale answer for a chat
 *  the user already left never paints. */
export function useRelatedGoals(storedSessionId: null | string): {
  error: boolean
  goals: RelatedGoal[]
} {
  const [state, setState] = useState<{
    error: boolean
    goals: RelatedGoal[]
    id: null | string
  }>({
    error: false,
    goals: [],
    id: null
  })

  useEffect(() => {
    if (!storedSessionId) {
      return
    }

    // Per-effect generation: a reply for a chat the user left, or an older focus reload, never paints.
    let latest = 0
    let live = true

    const load = () => {
      const token = ++latest

      fetchRelatedGoals(storedSessionId).then(
        goals => {
          if (live && token === latest && goals) {
            setState({ error: false, goals, id: storedSessionId })
          }
        },
        () => {
          if (live && token === latest) {
            setState({ error: true, goals: [], id: storedSessionId })
          }
        }
      )
    }

    load()
    window.addEventListener('focus', load)

    const unlistenGateway = $gatewayState.listen((next, previous) => {
      if (next === 'open' && previous !== 'open') {
        load()
      }
    })

    return () => {
      live = false
      window.removeEventListener('focus', load)
      unlistenGateway()
    }
  }, [storedSessionId])

  return state.id === storedSessionId ? state : { error: false, goals: [] }
}

interface RelatedChatsSectionProps {
  goal: RelatedGoal
  storedSessionId: string
}

export function RelatedChatsSection({ goal, storedSessionId }: RelatedChatsSectionProps) {
  const { t } = useI18n()
  const copy = t.relatedChats
  const navigate = useNavigate()
  const others = goal.chats.filter(chat => !chat.current).length

  const open = useCallback(
    (chat: RelatedChat, event: KeyboardEvent | MouseEvent) => {
      const ownerRoute = relatedChatOwnerRoute(storedSessionId)
      requestSessionResume(chat.session_id)
      openSession(chat.session_id, navigate, openSessionIntentFromModifiers(event), {
        workspaceMode: 'sessions',
        ...(ownerRoute ? { ownerRoute } : {})
      })
    },
    [navigate, storedSessionId]
  )

  return (
    <StatusSection
      defaultCollapsed={false}
      icon={<Codicon name="target" size="0.85rem" />}
      label={copy.label(goal.title, others)}
    >
      {goal.chats.map(chat => {
        const title = chat.title || copy.untitled

        if (chat.current) {
          return (
            <StatusRow key={chat.session_id} leading={<Codicon name="comment" size="0.8rem" />}>
              <span className="truncate text-muted-foreground">{title}</span>
              <span className="ml-1.5 shrink-0 text-muted-foreground/70">· {copy.thisChat}</span>
            </StatusRow>
          )
        }

        if (!chat.available) {
          return (
            <StatusRow key={chat.session_id} leading={<Codicon name="circle-slash" size="0.8rem" />}>
              <span className="truncate text-muted-foreground/70" data-related-chat-unavailable={chat.session_id}>
                {copy.unavailable}
              </span>
              <span className="ml-1.5 min-w-0 truncate text-muted-foreground/60">· {copy.unavailableHint}</span>
            </StatusRow>
          )
        }

        return (
          <StatusRow
            key={chat.session_id}
            leading={<Codicon name="comment-discussion" size="0.8rem" />}
            onActivate={event => open(chat, event)}
          >
            <span aria-label={copy.open(title)} className="truncate" data-related-chat={chat.session_id}>
              {title}
            </span>
          </StatusRow>
        )
      })}
    </StatusSection>
  )
}

/** One muted line when the read itself failed: an empty list must not pass for "no related chats". */
export function RelatedChatsLoadFailed() {
  const { t } = useI18n()

  return (
    <StatusRow leading={<Codicon name="warning" size="0.8rem" />}>
      <span className="truncate text-muted-foreground">{t.relatedChats.loadFailed}</span>
    </StatusRow>
  )
}
