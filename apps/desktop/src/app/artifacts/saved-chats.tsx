import { useStore } from '@nanostores/react'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { BookmarkFilled } from '@/lib/icons'
import { normalize } from '@/lib/text'
import { fmtDayTime } from '@/lib/time'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { notifyError } from '@/store/notifications'
import { requestSavedMessageJump, type SavedMessage, setMessageSaved } from '@/store/saved-messages'
import { requestSessionResume } from '@/store/session'

import { useSavedMessages } from '../chat/use-saved-messages'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { openSession } from '../open-session'

import { ARTIFACT_FILTERS } from './artifact-utils'

// Bookmarks are private references, never part of the shared file/link index.
const WITH_CHAT = [...ARTIFACT_FILTERS, 'chat'] as const

export function useArtifactTabs() {
  const { t } = useI18n()
  const saved = useSavedMessages(useStore($focusedAgentOwner))
  const [active, select] = useRouteEnumParam('tab', saved ? WITH_CHAT : ARTIFACT_FILTERS, 'all')
  const chat = active === 'chat' ? saved : null
  const extra = saved ? [{ id: 'chat', label: t.artifacts.chat, meta: saved.rows.length }] : []

  return { active, select, chat, extra, filter: active === 'chat' ? ('all' as const) : active }
}

export function SavedChats({
  saved,
  query
}: {
  saved: NonNullable<ReturnType<typeof useSavedMessages>>
  query: string
}) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const [role, setRole] = useState('all')
  const { owner, rows } = saved
  const labels = {
    all: t.artifacts.tabAll,
    user: t.assistant.thread.replyTargetUser,
    assistant: t.assistant.thread.replyTargetAgent
  }
  const needle = normalize(query)
  const visible = rows.filter(
    row =>
      (role === 'all' || row.role === role) &&
      (!needle || normalize(`${row.preview} ${row.title} ${row.sessionId}`).includes(needle))
  )

  function open({ sessionId, rowId, mode, targetProfile }: SavedMessage) {
    const ownerRoute = { ...owner, ...(mode ? { mode } : {}), ...(targetProfile ? { targetProfile } : {}) }
    requestSavedMessageJump({ ...ownerRoute, sessionId, rowId }, () => notifyError(null, t.artifacts.bookmarkMissing))
    requestSessionResume(sessionId, ownerRoute)
    openSession(sessionId, navigate, 'in-place', { workspaceMode: 'sessions', ownerRoute })
  }

  return (
    <div className="flex flex-col gap-2 px-3 py-2">
      <div className="flex gap-1">
        {Object.entries(labels).map(([value, label]) => (
          <Button
            aria-pressed={role === value}
            key={value}
            onClick={() => setRole(value)}
            size="xs"
            variant={role === value ? 'secondary' : 'ghost'}
          >
            {label}
          </Button>
        ))}
      </div>
      {!visible.length && (
        <p className="py-6 text-center text-sm text-muted-foreground">{t.artifacts.noSavedMessages}</p>
      )}
      {visible.map(item => (
        <div
          className="flex items-center gap-2 rounded-lg border border-border px-3 py-2"
          key={JSON.stringify([item.targetProfile, item.sessionId, item.rowId])}
        >
          <button className="min-w-0 flex-1 text-start" onClick={() => open(item)} type="button">
            <span className="block truncate text-xs text-muted-foreground">
              {labels[item.role]} · {item.title} · {fmtDayTime.format(new Date(item.timestamp))}
            </span>
            <span className="mt-1 line-clamp-3 text-sm wrap-anywhere" dir="auto">
              {item.preview}
            </span>
          </button>
          <Button
            aria-label={t.artifacts.removeBookmark}
            onClick={() => {
              if (!setMessageSaved(owner, item, false)) {
                notifyError(null, t.artifacts.bookmarkFailed)
              }
            }}
            size="icon"
            variant="ghost"
          >
            <BookmarkFilled className="size-4" />
          </Button>
        </div>
      ))}
    </div>
  )
}
