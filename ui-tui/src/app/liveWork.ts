import type { SessionControlSnapshot } from '@hermes/shared/gateway-events'
import type { AnyGatewayEvent, SessionActiveListResponse, SubagentListResponse } from '@hermes/shared/gateway-types'
import { useEffect } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import { asRpcResult } from '../lib/rpc.js'

import { applyAgentSnapshot } from './agentRoster.js'
import { noteLiveSessions } from './backgroundSessionNotices.js'
import { applyLiveSessionRoster, requestLiveSessions } from './liveSessions.js'
import { applyControlSnapshot } from './loopStatus.js'
import { applyProcessSnapshot, type ProcessEntry } from './processRoster.js'
import { getUiState, patchUiState } from './uiStore.js'

/** Cadence against a gateway that does not push `live_work.changed`, and the retry after a failed read. */
export const LIVE_WORK_POLL_MS = 1500

/** With push, the timer only covers a missed event. */
export const LIVE_WORK_BACKSTOP_MS = 30_000

/** Which of this view's lists an event moved: the dock (`subagent.list`, `process.list`) and the
 * live-session roster (`session.list`), whose title for this session also moves with its stored row. */
export function liveWorkMoved(
  ev: AnyGatewayEvent,
  sid: string,
  storedSid: null | string
): { dock: boolean; roster: boolean } {
  if (ev.type === 'live_work.changed') {
    const ids = ev.payload?.session_ids

    return { dock: !ids || ids.includes(sid), roster: ev.payload?.roster === true }
  }

  if (ev.type === 'sessions.changed') {
    const changes = ev.payload?.changes
    const mine = (id: string) => id === sid || id === storedSid

    return { dock: false, roster: !changes || changes.some(c => c.full_refresh || c.session_ids?.some(mine)) }
  }

  return { dock: false, roster: false }
}

/** A list read that events may overlap: a reply older than the last applied one is dropped, and a
 * failed read is tried again unless a later one was sent. */
function latestRead<T>(read: () => Promise<unknown>, apply: (result: T) => void) {
  let sent = 0
  let applied = 0
  let stopped = false
  let retry: ReturnType<typeof setTimeout> | undefined

  const run = () => {
    clearTimeout(retry)
    const ticket = ++sent

    read()
      .then(raw => {
        const result = asRpcResult<T & object>(raw)

        if (!stopped && result && ticket > applied) {
          applied = ticket
          apply(result as T)
        }
      })
      .catch(() => {
        if (!stopped && ticket === sent) {
          retry = setTimeout(run, LIVE_WORK_POLL_MS)
        }
      })
  }

  const stop = () => {
    stopped = true
    clearTimeout(retry)
  }

  return { run, stop }
}

/** Keeps the dock, the live-session roster and the goal/loop bars current: the lists are pushed by a gateway that advertises
 * `live_work_events`, polled on an older one. */
export function useLiveWork(gw: GatewayClient, sys: (text: string) => void, ui: ReturnType<typeof getUiState>) {
  const { gatewayConnected, liveWorkEvents, sid } = ui

  useEffect(() => {
    if (!sid) {
      patchUiState({ liveSessionCount: 0, sessionTitle: '' })

      return
    }

    // Offline (sid kept across a socket close): each poll would re-dial through
    // ensureAttachedWebSocket and collapse GatewayClient's backoff (B2-20).
    if (gatewayConnected === false) {
      return
    }

    let stopped = false
    applyAgentSnapshot(sid)
    applyProcessSnapshot(sid)
    applyControlSnapshot(sid)
    const shown = () => getUiState().sid === sid

    // Goal/loop state changes only on their slash commands, a judged turn or a loop wakeup, all of which push
    // `session.control.update`; read it once per session instead of polling state.db.
    gw.request<{ control: SessionControlSnapshot }>('session.control.read', { session_id: sid })
      .then(raw => {
        const result = asRpcResult<{ control: SessionControlSnapshot }>(raw)

        if (!stopped && result && shown()) {
          applyControlSnapshot(sid, result.control)
        }
      })
      .catch(() => {})

    const agents = latestRead<SubagentListResponse>(
      () => gw.request('subagent.list', { session_id: sid }),
      result => shown() && applyAgentSnapshot(sid, result)
    )

    const processes = latestRead<{ processes: ProcessEntry[] }>(
      () => gw.request('process.list', { session_id: sid }),
      result => shown() && applyProcessSnapshot(sid, result.processes ?? [])
    )

    const roster = latestRead<SessionActiveListResponse>(
      () => requestLiveSessions(gw, getUiState().sid),
      result => {
        if (result.sessions) {
          noteLiveSessions(gw, result.sessions, sys, () => !stopped)
          applyLiveSessionRoster(result.sessions)
        }
      }
    )

    const reads = [agents, processes, roster]
    const refresh = () => reads.forEach(read => read.run())

    const onEvent = (ev: AnyGatewayEvent) => {
      const moved = liveWorkMoved(ev, sid, getUiState().storedSid)

      if (moved.dock) {
        agents.run()
        processes.run()
      }

      if (moved.roster) {
        roster.run()
      }
    }

    refresh()
    const timer = setInterval(refresh, liveWorkEvents ? LIVE_WORK_BACKSTOP_MS : LIVE_WORK_POLL_MS)

    if (liveWorkEvents) {
      gw.on('event', onEvent)
    }

    return () => {
      stopped = true
      clearInterval(timer)
      gw.off('event', onEvent)
      reads.forEach(read => read.stop())
    }
  }, [gw, sys, sid, gatewayConnected, liveWorkEvents])
}
