import type { CanonicalRpcMethods, SubagentRuntimeRoute } from '@hermes/shared/gateway-events'
import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { useI18n } from '@/i18n'
import { reasoningEffortLabel } from '@/lib/reasoning-effort'
import { $gatewayState } from '@/store/session'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'

import { useSessionView } from './session-view'

type RouteInfo = CanonicalRpcMethods['session.info']['result']
const rejectUnowned = async <T,>(): Promise<T> => {
  throw new Error('Subagent owner unavailable')
}

/** The watch window has no composer model pill. Read the child's own stored
 * dispatch from its owner, independently of the parent's or the profile's
 * picker. Refresh while the child is still running so fallback is visible. */
export function SubagentRouteHeader() {
  const { t } = useI18n()
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  const gatewayState = useStore($gatewayState)
  const visible = usePaneVisible()
  const sessionOwner = JSON.stringify(knownOwnerForSession(sessionId))
  const [snapshot, setSnapshot] = useState<{ sessionId: string; owner: string; route: SubagentRuntimeRoute } | null>(
    null
  )

  useEffect(() => {
    if (!sessionId || !visible) {
      return
    }

    let cancelled = false
    let pending = false
    let nextRefresh = 0
    const refresh = async () => {
      if (pending || Date.now() < nextRefresh || document.visibilityState === 'hidden') {
        return
      }
      pending = true
      const owner = JSON.stringify(knownOwnerForSession(sessionId))
      try {
        const result = await requestForOwnedSession<RouteInfo>(sessionId, rejectUnowned, 'session.info', {
          session_id: sessionId
        })
        if (!cancelled && owner === JSON.stringify(knownOwnerForSession(sessionId))) {
          const route = result.subagent_route ?? {}
          setSnapshot({ sessionId, owner, route })
          // A continued delegation can reuse the child id; retain a slow,
          // visible-only backstop rather than permanently freezing a finished run.
          nextRefresh = route.finished ? Date.now() + 30_000 : 0
        }
      } catch {
        // Retain the last observed route while reconnecting. Never replace it
        // with the ambient model selection when the owning backend is offline.
      } finally {
        pending = false
      }
    }

    void refresh()
    const timer = window.setInterval(() => void refresh(), 5_000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [sessionId, sessionOwner, visible, gatewayState])

  const route = snapshot?.sessionId === sessionId && snapshot.owner === sessionOwner ? snapshot.route : undefined
  const effort = route?.effort
  const displayEffort =
    effort === 'provider_default'
      ? t.agents.routeDefault
      : effort === 'unsupported'
        ? t.agents.routeUnsupported
        : effort
          ? reasoningEffortLabel(effort)
          : t.agents.routeUnknown

  return (
    <header
      aria-live="polite"
      className="relative flex shrink-0 flex-wrap gap-x-3 gap-y-0.5 border-b border-(--ui-stroke-tertiary) px-3 py-1.5 text-xs text-(--ui-text-secondary)"
      data-slot="subagent-route-header"
    >
      <span className="min-w-0 max-w-full break-all select-text">
        {t.agents.routeModel}: {route?.model || t.agents.routeUnknown}
      </span>
      <span className="min-w-0 max-w-full break-all select-text">
        {t.agents.routeProvider}: {route?.provider || t.agents.routeUnknown}
      </span>
      <span className="select-text">
        {t.agents.routeEffort}: {displayEffort}
      </span>
    </header>
  )
}
