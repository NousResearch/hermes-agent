import type { SessionSummaryParams, SessionSummaryResult, SummarySections } from '@hermes/shared/gateway-events'
import { useEffectEvent, useLayoutEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $gatewayActivationEpoch } from '@/store/gateway-activation-epoch'
import {
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows
} from '@/store/session'
import { isSessionOwnerRoute, requestForSessionProfile, type SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionTiles, knownOwnerForSession } from '@/store/session-states'

const fields = ['decisions', 'completed', 'outstanding'] as const
interface Preview {
  coverage: string
  count: number
  last: number
  provider: string
  model: string
}
interface Draft extends Preview {
  text: Record<keyof SummarySections, string>
}
interface Target {
  owner: SessionOwnerRoute | null
  sessionId: string
}
interface Props {
  ownerRoute?: SessionOwnerRoute
  sessionId: string
  profile?: string
  surface: 'tab' | 'row'
  title: string
  onClose: () => void
}
type Problem = 'changed' | 'unsupported' | 'restricted' | 'failed'
type State = 'loading' | 'generating' | 'done' | Problem | Preview

// Shared across the tab, row and context menus in this window, never serialized.
const drafts = new Map<string, Draft>()
$gatewayActivationEpoch.listen(() => drafts.clear())

function previewOf(result: SessionSummaryResult): Preview | null {
  const { coverage, message_count: count, last_row_id: last, model, provider } = result
  if (
    typeof coverage !== 'string' ||
    !/^[a-f0-9]{64}$/.test(coverage) ||
    typeof provider !== 'string' ||
    !provider.trim() ||
    typeof model !== 'string' ||
    !model.trim() ||
    !count ||
    !Number.isSafeInteger(count) ||
    count < 1 ||
    !last ||
    !Number.isSafeInteger(last) ||
    last < 1
  ) {
    return null
  }
  return { coverage, count, last, model, provider }
}

function matches(preview: Preview, result: Preview) {
  return (
    preview.coverage === result.coverage &&
    preview.provider === result.provider &&
    preview.model === result.model &&
    preview.count === result.count &&
    preview.last === result.last
  )
}

function validSections(value: SessionSummaryResult['summary']): value is SummarySections {
  return !!value && fields.every(key => Array.isArray(value[key]) && value[key].every(line => typeof line === 'string'))
}

function keyOf({ owner, sessionId }: Target) {
  return JSON.stringify([sessionId, owner && [owner.connectionId, owner.profile, owner.targetProfile ?? owner.profile]])
}

export function SessionSummary({ ownerRoute, profile, surface, sessionId, title, onClose }: Props) {
  // Rows carry their own identity. Tabs can point at a background machine even
  // when another gateway lists the same id and profile. Never guess from focus.
  const resolveTarget = (): Target => {
    const route = ownerRoute ?? knownOwnerForSession(sessionId)
    if (
      !isSessionOwnerRoute(route) ||
      !route.connectionId.trim() ||
      !route.profile.trim() ||
      (route.targetProfile !== undefined && !route.targetProfile.trim()) ||
      (!ownerRoute && surface === 'row' && profile && profile !== route.profile && profile !== route.targetProfile)
    ) {
      return { sessionId, owner: null }
    }
    return { sessionId, owner: route }
  }
  const [target] = useState(resolveTarget)
  const key = keyOf(target)
  const [draft, setDraft] = useState(() => drafts.get(key))
  const [state, setState] = useState<State>('loading')
  const pending = useRef<AbortController | null>(null)
  const { t } = useI18n()
  const copy = t.sidebar.row.summary
  const sameRoute = useStoresSelector(
    [$sessionOwnerHintsVersion, $sessionTiles, $sessions, $unlistedSessionOwnerRows, $cronSessions, $messagingSessions],
    () => key === keyOf(resolveTarget())
  )

  function save(next: Draft) {
    drafts.set(key, next)
    setDraft(next)
  }

  async function request(confirmed?: Preview) {
    if (pending.current || !sameRoute || key !== keyOf(resolveTarget())) {
      return
    }
    const route = target.owner
    if (!route) {
      return setState('unsupported')
    }
    const controller = new AbortController()
    pending.current = controller
    setState(confirmed ? 'generating' : 'loading')
    const params: SessionSummaryParams = {
      profile: route.targetProfile ?? route.profile,
      session_id: target.sessionId,
      ...(confirmed ? { action: 'generate', coverage: confirmed.coverage } : { action: 'preview' })
    }
    try {
      const result = await requestForSessionProfile<SessionSummaryResult>(
        route,
        () => Promise.reject(new Error('Missing summary owner')),
        'session.summary',
        { ...params },
        90_000, // Allow for the queue as well as the 30-second provider deadline.
        controller.signal
      )
      if (controller.signal.aborted || key !== keyOf(resolveTarget())) {
        return
      }
      if (result.session_id !== target.sessionId) {
        return setState('failed')
      }
      const { status, summary } = result
      if (status === 'changed' || status === 'restricted' || status === 'unsupported') {
        return setState(status)
      }
      const preview = previewOf(result)
      if (!preview) {
        return setState('failed')
      }
      if (!confirmed) {
        return setState(status === 'ready' ? preview : 'failed')
      }
      if (!matches(confirmed, preview)) {
        return setState('changed')
      }
      if (status !== 'generated' || !validSections(summary)) {
        return setState('failed')
      }
      save({
        ...confirmed,
        text: {
          decisions: summary.decisions.join('\n'),
          completed: summary.completed.join('\n'),
          outstanding: summary.outstanding.join('\n')
        }
      })
      setState('done')
    } catch {
      // Provider/transport errors can echo private input.
      if (!controller.signal.aborted) {
        setState('failed')
      }
    } finally {
      if (pending.current === controller) {
        pending.current = null
      }
    }
  }

  const previewOnOpen = useEffectEvent(() => void request())
  const dismiss = useEffectEvent(onClose)

  useLayoutEffect(() => {
    if (!sameRoute) {
      dismiss()
      return
    }
    const stop = $gatewayActivationEpoch.listen(() => {
      pending.current?.abort()
      dismiss()
    })
    previewOnOpen()
    return () => {
      stop()
      pending.current?.abort()
      pending.current = null
    }
  }, [sameRoute])

  if (!sameRoute) {
    return null
  }
  const preview = typeof state === 'object' ? state : null
  const busy = state === 'loading' || state === 'generating'
  const error =
    typeof state === 'string' && state !== 'loading' && state !== 'generating' && state !== 'done' ? state : null
  const added = preview && draft && preview.last > draft.last ? preview.count - draft.count : 0

  return (
    <Dialog
      onOpenChange={open => {
        if (!open) {
          onClose()
        }
      }}
      open
    >
      <DialogContent className="max-h-[90dvh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="break-words">
            {t.sidebar.row.summaryTitle} · {title}
          </DialogTitle>
          <DialogDescription>{copy.notice}</DialogDescription>
          <p className="text-sm">{copy.requirements}</p>
        </DialogHeader>
        {busy && <p role="status">{state === 'generating' ? copy.generating : t.common.loading}</p>}
        {error && <p role="alert">{copy[error]}</p>}
        {preview && (
          <div className="space-y-2 break-words text-sm">
            <p>
              {copy.provider}: <bdi>{preview.provider}</bdi> · {copy.model}: <bdi>{preview.model}</bdi>
            </p>
            <p>{copy.scope(preview.count)}</p>
            {draft && (
              <p role="status">{matches(draft, preview) ? copy.current : added > 0 ? copy.added(added) : copy.stale}</p>
            )}
          </div>
        )}
        {draft &&
          fields.map(field => (
            <label className="grid gap-1 text-sm" key={field}>
              {copy[field]}
              <Textarea
                disabled={state === 'generating'}
                onChange={event => save({ ...draft, text: { ...draft.text, [field]: event.target.value } })}
                rows={3}
                value={draft.text[field]}
              />
            </label>
          ))}
        {preview && draft && <p className="text-sm">{copy.replacing}</p>}
        <DialogFooter>
          <Button onClick={onClose} type="button" variant="ghost">
            {t.common.close}
          </Button>
          {preview ? (
            <Button onClick={() => void request(preview)} type="button">
              {draft ? copy.update : copy.generate}
            </Button>
          ) : (
            !busy && (
              <Button onClick={() => void request()} type="button">
                {copy.retry}
              </Button>
            )
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
