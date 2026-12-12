import { useEffect, useRef, useState } from 'react'

import { listPreparedImageDrafts, removePreparedSubmission } from '@/app/session/hooks/use-prompt-actions/prepared-submissions'
import { captureSubmissionDestination } from '@/app/session/hooks/use-prompt-actions/submission-destination'
import type { GatewayRequest } from '@/app/session/hooks/use-prompt-actions/utils'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { ComposerAttachment } from '@/store/composer'
import { notifyError } from '@/store/notifications'

interface Props {
  sessionKey: string | null
  request: GatewayRequest
  occupied: boolean
  /**
   * The user's already-sent message texts for this session. A prepared draft
   * whose text already appears here has landed, so its recovery is moot: it is
   * retired on load instead of being offered again.
   */
  userHistory?: readonly string[]
  /** `id` is the retained send's identity: sending the restored draft unchanged retries it. */
  onRestore: (text: string, attachments: ComposerAttachment[], id: string) => void
}

export function PreparedImageRecovery({ sessionKey, request, occupied, userHistory = [], onRestore }: Props) {
  const { t } = useI18n()
  const [drafts, setDrafts] = useState<Awaited<ReturnType<typeof listPreparedImageDrafts>>>([])
  const scopeKey = captureSubmissionDestination(sessionKey, request).scopeKey
  const userHistoryRef = useRef(userHistory)
  userHistoryRef.current = userHistory

  useEffect(() => {
    let cancelled = false
    setDrafts([])

    if (sessionKey) {
      void listPreparedImageDrafts(sessionKey, scopeKey).then(entries => {
        // Reconcile against the transcript: a draft whose text matches an
        // already-sent user message has landed (even when its retirement was
        // lost — crash, an older build, or a path that never reached the
        // success cleanup). Retire it silently rather than offering it forever.
        const delivered = new Set(userHistoryRef.current.map(text => text.trim()))
        for (const entry of entries) {
          if (delivered.has(entry.text.trim())) {
            void removePreparedSubmission(entry.key, entry.id).catch(error => console.warn('[prepared-submission-reconcile]', error))
          }
        }

        if (!cancelled) { setDrafts(entries.filter(entry => !delivered.has(entry.text.trim()))) }
      }).catch(error => {
        if (!cancelled) { notifyError(error, t.composer.restoreImageDraft) }
      })
    }

    return () => { cancelled = true }
  }, [sessionKey, scopeKey, t.composer.restoreImageDraft])

  return drafts.map(draft => (
    <div className="flex items-center gap-2 rounded-md border bg-background px-3 py-2 text-xs" key={draft.key}>
      <span className="min-w-0 flex-1 truncate">{draft.text || draft.attachments.map(attachment => attachment.label).join(', ')}</span>
      <Button disabled={occupied} onClick={() => {
        onRestore(draft.text, draft.attachments, draft.id)
        setDrafts(current => current.filter(entry => entry.key !== draft.key))
      }} size="sm" type="button" variant="outline">{t.composer.restoreImageDraft}</Button>
      <Button aria-label={t.composer.dismissImageDraft} onClick={() => {
        void removePreparedSubmission(draft.key, draft.id).catch(error => notifyError(error, t.composer.dismissImageDraft))
        setDrafts(current => current.filter(entry => entry.key !== draft.key))
      }} size="sm" type="button" variant="ghost">✕</Button>
    </div>
  ))
}
