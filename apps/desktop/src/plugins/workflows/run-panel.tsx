import { host, useQuery } from '@hermes/plugin-sdk'
import { useState } from 'react'

import type { WorkflowRequest } from './api'
import { type Run, type RunSummary, type StepKind, stepOutcome, stepTitle } from './model'

interface RunPanelProps {
  connection: string
  request: WorkflowRequest
  history: ReturnType<typeof useWorkflowRuns>['history']
  runId: string
  run?: Run
  runError?: Error | null
  refresh: () => Promise<unknown>
  select: (id: string) => void
  loadTestData: (run: Run) => void
  report: (error: unknown) => void
}

const FINISHED = new Set(['completed', 'failed', 'cancelled', 'interrupted'])

/** Share the selected run and use the latest one as an example when editing a condition. */
export function useWorkflowRuns(connection: string, profile: string, request: WorkflowRequest,
  workflow: string | undefined, selected: string, kind?: StepKind) {
  const scope = ['workflows', connection, profile]
  const history = useQuery<RunSummary[]>({
    enabled: Boolean(workflow),
    queryKey: [...scope, 'history', workflow],
    queryFn: () => request(`/${workflow}/runs`),
    refetchInterval: 3000
  })
  const latest = kind === 'if' || kind === 'switch' ? history.data?.[0]?.id : undefined
  const id = selected || latest || ''
  const detail = useQuery<Run>({
    enabled: Boolean(id),
    queryKey: [...scope, 'run', id],
    queryFn: () => request(`/runs/${id}`),
    refetchInterval: query => query.state.data && FINISHED.has(query.state.data.status) ? false : 1200
  })
  return { history, example: detail.data, run: selected ? detail.data : undefined,
    runError: selected ? detail.error : null, refresh: detail.refetch }
}

/** Read durable run history and apply controls to the selected run. */
export function RunPanel({ connection, request, history, runId, run, runError, refresh,
  select, loadTestData, report }: RunPanelProps) {
  const [busy, setBusy] = useState(false)
  const trigger = run?.definition.scenario.steps.find(step => step.id === run.trigger)

  /** Apply a control request and refresh both the selected run and its history row. */
  async function control(action: string, step?: string) {
    setBusy(true)
    try {
      await request(`/runs/${runId}/control`, 'POST', { action, step })
      await Promise.all([refresh(), history.refetch()])
    } catch (error) {
      report(error)
    } finally {
      setBusy(false)
    }
  }

  return <section className="workflows-panel workflows-run" aria-label="Run history">
    <div className="workflows-actions workflows-history-header">
      <select aria-label="Run to inspect" value={runId} onChange={event => select(event.target.value)}>
        <option value="">Select a run</option>
        {runId && !history.data?.some(item => item.id === runId) && <option value={runId}>Latest run</option>}
        {history.data?.map(item => <option key={item.id} value={item.id}>
          {new Date(item.created * 1000).toLocaleString()} · {item.status}
        </option>)}
      </select>
    </div>
    {history.error && <p role="alert">{history.error.message}</p>}
    {runError && <p role="alert">{runError.message}</p>}
    {run && <>
      <div className="workflows-actions workflows-run-summary">
        <strong>{run.status}</strong><small>{run.source} · {run.id.slice(0, 12)}</small>
        {trigger && <small>From {stepTitle(trigger)}</small>}
        {run.test?.through && <small>Through {run.definition.scenario.steps.find(step => step.id === run.test?.through)?.config.title
          || run.test.through}</small>}
        <button type="button" onClick={() => loadTestData(run)}>Use as test data</button>
        {run.control && <small>{run.control} requested</small>}
        {!FINISHED.has(run.status) && <>
          <button type="button" disabled={busy || Boolean(run.control)} onClick={() => void control(run.status === 'paused' ? 'resume' : 'pause')}>
            {run.status === 'paused' ? 'Resume' : 'Pause'}
          </button>
          <button type="button" disabled={busy || run.control === 'cancel'} onClick={() => void control('cancel')}>Cancel</button>
        </>}
      </div>
      <ol>
        {run.definition.scenario.steps.map(step => {
          const item = run.nodes[step.id]
          return <li key={step.id}>
            <div className="workflows-actions workflows-run-step">
              <strong>{stepTitle(step)}</strong><small>{stepOutcome(item)}</small>
              {item?.session_id && item.profile && <button type="button" onClick={() => {
                const owner = item.profile!
                void host.openSession(item.session_id!, {
                  profile: owner, route: { connectionId: connection, mode: connection === 'local' ? 'local' : 'remote', profile: owner, targetProfile: owner }, intent: 'tab'
                }).catch(report)
              }}>Open session</button>}
            </div>
            {item?.status === 'approval' && <>
              <p>{step.config.message}</p>
              <div className="workflows-actions">
                <button type="button" disabled={busy} onClick={() => void control('approve', step.id)}>Approve</button>
                <button type="button" disabled={busy} onClick={() => void control('reject', step.id)}>Reject</button>
              </div>
            </>}
            {item?.error && <p role="alert">{item.error}</p>}
            {item?.output !== undefined &&
              <details><summary>Output</summary><pre>{JSON.stringify(item.output, null, 2)}</pre></details>}
          </li>
        })}
      </ol>
    </>}
  </section>
}
