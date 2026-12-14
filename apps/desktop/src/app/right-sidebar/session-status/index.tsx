import './session-status-pane.css'

import { useStore } from '@nanostores/react'
import { type ReactElement, useState } from 'react'

import type { OverviewStatus } from '@/app/redesign/overview-status'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { $focusedSessionIsTile, $focusedStoredSessionId, TILE_PANE_PREFIX } from '@/store/session-focus'
import { $focusedRuntimeId } from '@/store/session-states'
import { todoListActive } from '@/store/todos'

import { ContextShareBar } from './context-share-bar'
import { MaterialsSection } from './materials-section'
import { type SessionStatusCopy, useSessionStatusCopy } from './session-status-copy'
import { type SessionStatusData, useSessionStatusData } from './use-session-status-data'

function statusLabel(copy: SessionStatusCopy, status: OverviewStatus): string {
  switch (status) {
    case 'ready':
      return copy.statusReady
    case 'needs-you':
      return copy.statusNeedsInput
    case 'offline':
      return copy.statusError
    case 'working':
    case 'thinking':
    case 'still-working':
    case 'background':
      return copy.statusWorking
  }
}

const REVIEW_TARGET_MAP = new Map<string, readonly string[]>([
  [
    'clarify',
    [
      '[data-clarify-batch] :is(button, input, textarea, select, [tabindex]:not([tabindex="-1"]))',
      '[data-slot="clarify-inline"] :is(button, input, textarea, select, [tabindex]:not([tabindex="-1"]))'
    ]
  ],
  ['approval', ['[data-slot="tool-approval-stack"] button']],
  ['sudo', ['[data-slot="sudo-card"] :is(button, input, textarea)']],
  ['secret', ['[data-slot="secret-card"] :is(button, input, textarea)']]
])

const ALL_REVIEW_TARGETS: readonly string[] = [...REVIEW_TARGET_MAP.values()].flat()

const escapeAttr = (value: string) => value.replace(/\\/g, '\\\\').replace(/"/g, '\\"')

const visible = (element: HTMLElement) => {
  if (element.closest('[hidden], [inert], [aria-hidden="true"], [data-pane-hidden]')) {
    return false
  }

  const rect = element.getBoundingClientRect()

  return rect.width > 0 && rect.height > 0
}

function focusReviewTarget(needKey: string, focusedId: null | string) {
  const kind = needKey.split(':')[0] ?? ''
  const preferred = REVIEW_TARGET_MAP.get(kind) ?? []
  const selectors = preferred.length
    ? [...preferred, ...ALL_REVIEW_TARGETS.filter(s => !preferred.includes(s))]
    : ALL_REVIEW_TARGETS

  const anchor = $focusedSessionIsTile.get() && focusedId ? `${TILE_PANE_PREFIX}${focusedId}` : 'workspace'
  const escaped = escapeAttr(anchor)

  // Real chat surfaces (primary workspace & split tiles) carry `data-session-anchor` (app/chat/index.tsx).
  // Stay strictly inside the focused chat surface when chat surfaces are mounted so clicking Review
  // never jumps to another session's approval card — and never gets blocked by unrelated keep-alive
  // hosts such as Terminal panes.
  const chatSurfaces = [...document.querySelectorAll<HTMLElement>('[data-session-anchor]')].filter(visible)
  let scopes: HTMLElement[]

  if (chatSurfaces.length > 0) {
    scopes = chatSurfaces.filter(surface => surface.getAttribute('data-session-anchor') === anchor)
  } else {
    const paneHosts = [
      ...document.querySelectorAll<HTMLElement>(`[data-pane-host="${escaped}"], [data-pane-id="${escaped}"]`)
    ].filter(visible)
    const hasChatPaneHost =
      document.querySelector(
        '[data-pane-host="workspace"], [data-pane-id="workspace"], [data-pane-host^="session-tile:"], [data-pane-id^="session-tile:"]'
      ) !== null

    scopes = paneHosts.length > 0 ? paneHosts : hasChatPaneHost ? [] : [document.body]
  }

  for (const scope of scopes) {
    const control = selectors
      .flatMap(selector => [...scope.querySelectorAll<HTMLElement>(selector)])
      .find(candidate => !candidate.hasAttribute('disabled') && visible(candidate))

    if (control) {
      control.scrollIntoView?.({ block: 'nearest' })
      control.focus()

      return
    }
  }
}

/** The focused chat's status, context window and materials, in Hermes Portal's calm card rhythm. */
export function SessionStatusPane(): ReactElement | null {
  const visible = usePaneVisible()
  const focusedId = useStore($focusedStoredSessionId)
  const runtimeId = useStore($focusedRuntimeId)

  if (!visible) {
    return null
  }

  // Keyed on the chat so hover, selection, filter, disclosures and search never leak across a switch.
  return <SessionStatusBody key={focusedId ?? runtimeId ?? ''} />
}

function SessionStatusBody(): ReactElement {
  const copy = useSessionStatusCopy()
  const data = useSessionStatusData()
  const { env, materials, owner, status } = data

  const folder =
    env.cwd
      .replace(/[\\/]+$/, '')
      .split(/[\\/]/)
      .pop() || env.cwd
  const place = env.branch || (env.cwd ? folder : copy.detached)
  const metaParts = [env.model, place, owner.profile || 'default'].filter(Boolean)
  const metaTitle = [env.model, env.provider, env.cwd, env.branch].filter(Boolean).join(' · ')

  return (
    <section aria-label={copy.panelLabel} className="session-status" data-testid="session-status-pane">
      <div className="ss-header-block">
        <header className="ss-header">
          <h2 className="ss-title ss-truncate">{copy.heading}</h2>
          <span aria-live="polite" className="ss-status">
            <span aria-hidden className="ss-status-dot" data-status={status} />
            <span data-status={status}>{statusLabel(copy, status)}</span>
          </span>
          <Tip label={data.loading ? copy.refreshing : copy.refresh}>
            <button
              aria-label={data.loading ? copy.refreshing : copy.refresh}
              className="ss-icon-btn"
              disabled={!data.runtimeId || data.loading}
              onClick={data.refreshBreakdown}
              type="button"
            >
              <Codicon name="refresh" size="0.875rem" spinning={data.loading} />
            </button>
          </Tip>
        </header>

        <p className="ss-meta-line" data-section="environment" title={metaTitle || undefined}>
          {metaParts.map((part, index) => (
            <span className="ss-truncate" key={`${index}:${part}`}>
              {index > 0 && <span className="ss-meta-sep"> · </span>}
              {part}
            </span>
          ))}
          {env.remote && <span className="ss-meta-tag">{copy.remote}</span>}
          {env.yolo && (
            <span className="ss-meta-tag" data-tone="warn">
              {copy.yolo}
            </span>
          )}
        </p>
      </div>

      <ContextShareBar
        compact={data.compact}
        ledger={data.ledger}
        loading={data.loading}
        toolCalls={materials.totalToolCalls}
        turns={materials.turns}
      />

      <ActiveWork data={data} />

      <MaterialsSection
        cwd={env.cwd}
        items={data.items}
        materials={data.materials}
        owner={{
          connectionId: data.owner.connectionId,
          focusedId: data.focusedId,
          isRemote: env.remote,
          profile: data.owner.profile,
          runtimeId: data.runtimeId
        }}
      />
    </section>
  )
}

function ActiveWork({ data }: { data: SessionStatusData }): ReactElement | null {
  const copy = useSessionStatusCopy()
  const { background, needs, subagents, todos } = data.activeWork
  const [showCompleted, setShowCompleted] = useState(false)

  const liveSubagents = subagents.filter(item => item.status === 'running' || item.status === 'queued')
  const counted = todos.filter(todo => todo.status !== 'cancelled')
  const completedTodos = todos.filter(todo => todo.status === 'completed')
  const openTodos = todos.filter(todo => todo.status !== 'completed' && todo.status !== 'cancelled')
  const done = completedTodos.length
  const planActive = counted.length > 0 && todoListActive(todos)

  if (!needs.length && !planActive && !liveSubagents.length && !background.length) {
    return null
  }

  const visibleTodos = showCompleted || openTodos.length === 0 ? todos : openTodos

  return (
    <>
      {needs.length > 0 && (
        <section aria-label={copy.needsYou} className="ss-section" data-section="needs">
          <h3 className="ss-section-head">
            <span>{copy.needsYou}</span>
          </h3>
          <div className="ss-card">
            <ul aria-label={copy.needsYou} className="ss-list" data-testid="needs-you">
              {needs.map(item => (
                <li className="ss-need-row" key={item.key}>
                  <Codicon className="ss-need-icon" name="warning" size="1rem" />
                  <span className="ss-grow ss-truncate">{item.label}</span>
                  <button
                    className="ss-review-btn"
                    onClick={() => focusReviewTarget(item.key, data.focusedId)}
                    type="button"
                  >
                    {copy.review}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}

      {planActive && (
        <section aria-label={copy.plan} className="ss-section" data-section="active-work" data-testid="plan">
          <h3 className="ss-section-head">
            <span className="ss-section-lead">
              <span>{copy.plan}</span>
              <span className="ss-count-pill ss-num">
                {done}/{counted.length}
              </span>
            </span>
          </h3>
          <div className="ss-card">
            <div className="ss-progress-wrap">
              <div
                aria-label={copy.plan}
                aria-valuemax={counted.length}
                aria-valuemin={0}
                aria-valuenow={done}
                className="ss-progress"
                role="progressbar"
              >
                <span style={{ width: `${(done / counted.length) * 100}%` }} />
              </div>
            </div>
            <ul className="ss-list" id="ss-plan-list">
              {visibleTodos.map(todo => (
                <li
                  className="ss-line ss-todo"
                  data-depth={todo.parent ? 1 : 0}
                  data-status={todo.status}
                  key={todo.id}
                >
                  <span aria-hidden className="ss-todo-mark">
                    {todo.status === 'completed' && <Codicon name="check" size="0.625rem" />}
                  </span>
                  <span className="ss-grow ss-truncate">{todo.content}</span>
                </li>
              ))}
            </ul>
            {completedTodos.length > 0 && openTodos.length > 0 && (
              <button
                aria-controls="ss-plan-list"
                aria-expanded={showCompleted}
                className="ss-more-row"
                onClick={() => setShowCompleted(shown => !shown)}
                type="button"
              >
                {showCompleted ? copy.hideCompleted : copy.completedCount(completedTodos.length)}
              </button>
            )}
          </div>
        </section>
      )}

      {(liveSubagents.length > 0 || background.length > 0) && (
        <section aria-label={copy.activeWork} className="ss-section" data-section="active-work">
          <h3 className="ss-section-head">
            <span className="ss-section-lead">
              <span>{copy.activeWork}</span>
              <span className="ss-count-pill ss-num">{liveSubagents.length + background.length}</span>
            </span>
          </h3>
          <div className="ss-card">
            {liveSubagents.length > 0 && (
              <div className="ss-list" data-testid="subagents">
                {liveSubagents.map(item => (
                  <div className="ss-line" key={item.id}>
                    <span aria-hidden className="ss-status-dot" data-live={item.status === 'running'} />
                    <span className="ss-grow ss-truncate" title={item.goal}>
                      {item.goal}
                    </span>
                    {item.currentTool && <span className="ss-mrow-meta ss-truncate">{item.currentTool}</span>}
                  </div>
                ))}
              </div>
            )}

            {background.length > 0 && (
              <div className="ss-list" data-testid="background">
                {background.map(item => (
                  <div className="ss-line" key={item.id}>
                    <span aria-hidden className="ss-status-dot" data-live="true" />
                    <span className="ss-grow ss-truncate ss-mono" title={item.title}>
                      {item.title}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      )}
    </>
  )
}
