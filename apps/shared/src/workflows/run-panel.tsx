import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { useWorkflowHost, type WorkflowRequest } from './host'
import {
  type LoopIteration,
  type Run,
  type RunNode,
  type RunSummary,
  type Step,
  type StepKind,
  stepOutcome,
  stepTitle
} from './model'

interface RunPanelProps {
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
export function useWorkflowRuns(
  connection: string,
  profile: string,
  request: WorkflowRequest,
  workflow: string | undefined,
  selected: string,
  kind?: StepKind
) {
  const scope = ['workflows', connection, profile]
  const history = useQuery<RunSummary[]>({
    enabled: Boolean(workflow),
    queryKey: [...scope, 'history', workflow],
    queryFn: () => request(`/${workflow}/runs`),
    refetchInterval: 3000
  })
  const latest = kind === 'if' || kind === 'switch' || kind === 'loop' ? history.data?.[0]?.id : undefined
  const id = selected || latest || ''
  const detail = useQuery<Run>({
    enabled: Boolean(id),
    queryKey: [...scope, 'run', id],
    queryFn: () => request(`/runs/${id}`),
    refetchInterval: query => (query.state.data && FINISHED.has(query.state.data.status) ? false : 1200)
  })
  return {
    history,
    example: detail.data,
    run: selected ? detail.data : undefined,
    runError: selected ? detail.error : null,
    refresh: detail.refetch
  }
}

/** Read durable run history and apply controls to the selected run. */
export function RunPanel({
  request,
  history,
  runId,
  run,
  runError,
  refresh,
  select,
  loadTestData,
  report
}: RunPanelProps) {
  const { Button, Select } = useWorkflowHost()
  const [busy, setBusy] = useState(false)
  const trigger = run?.definition.scenario.steps.find(step => step.id === run.trigger)

  /** Apply a control request and refresh both the selected run and its history row. */
  async function control(action: string, step?: string, item?: RunNode) {
    setBusy(true)
    try {
      await request(`/runs/${runId}/control`, 'POST', {
        action,
        step,
        ...(item?.iteration === undefined ? {} : { iteration: item.iteration }),
        ...(item?.iteration_path ? { iteration_path: item.iteration_path } : {})
      })
      await Promise.all([refresh(), history.refetch()])
    } catch (error) {
      report(error)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section aria-label="Run history" className="workflows-panel workflows-run">
      <div className="workflows-actions workflows-history-header">
        <Select
          change={select}
          label="Run to inspect"
          options={[
            ...(runId ? [{ value: '', label: 'Clear selection' }] : []),
            ...(runId && !history.data?.some(item => item.id === runId) ? [{ value: runId, label: 'Latest run' }] : []),
            ...(history.data ?? []).map(item => ({
              value: item.id,
              label: `${new Date(item.created * 1000).toLocaleString()} · ${item.status}`
            }))
          ]}
          placeholder="Select a run"
          value={runId}
        />
      </div>
      {history.error && <p role="alert">{history.error.message}</p>}
      {runError && <p role="alert">{runError.message}</p>}
      {run && (
        <>
          <div className="workflows-actions workflows-run-summary">
            <strong>{run.status}</strong>
            <small>
              {run.source} · {run.id.slice(0, 12)}
            </small>
            {trigger && <small>From {stepTitle(trigger)}</small>}
            {run.test?.through && (
              <small>
                Through{' '}
                {run.definition.scenario.steps.find(step => step.id === run.test?.through)?.config.title ||
                  run.test.through}
              </small>
            )}
            <Button onClick={() => loadTestData(run)} type="button">
              Use as test data
            </Button>
            {run.control && <small>{run.control} requested</small>}
            {!FINISHED.has(run.status) && (
              <>
                <Button
                  disabled={busy || Boolean(run.control)}
                  onClick={() => void control(run.status === 'paused' ? 'resume' : 'pause')}
                  type="button"
                >
                  {run.status === 'paused' ? 'Resume' : 'Pause'}
                </Button>
                <Button
                  disabled={busy || run.control === 'cancel'}
                  onClick={() => void control('cancel')}
                  type="button"
                >
                  Cancel
                </Button>
              </>
            )}
          </div>
          <ol>
            {run.definition.scenario.steps.map(step => {
              const item = run.nodes[step.id]
              return (
                <li key={step.id}>
                  <StepResult node={item} report={report} step={step} />
                  {item?.status === 'approval' && !FINISHED.has(run.status) && (
                    <>
                      <p>{step.config.message}</p>
                      <div className="workflows-actions">
                        <Button disabled={busy} onClick={() => void control('approve', step.id, item)} type="button">
                          Approve
                        </Button>
                        <Button disabled={busy} onClick={() => void control('reject', step.id, item)} type="button">
                          Reject
                        </Button>
                      </div>
                    </>
                  )}
                  {run.loops?.[step.id]?.iterations.length ? (
                    <LoopHistory
                      iterations={run.loops[step.id].iterations}
                      key={run.id}
                      report={report}
                      steps={run.definition.scenario.steps}
                    />
                  ) : null}
                </li>
              )
            })}
          </ol>
        </>
      )}
    </section>
  )
}

/** Show a checkpoint's outcome with the same session link for current and archived items. */
function StepResult({ step, node, report }: { step: Step; node?: RunNode; report: (error: unknown) => void }) {
  const { Button, openSession } = useWorkflowHost()
  return (
    <>
      <div className="workflows-actions workflows-run-step">
        <strong>{stepTitle(step)}</strong>
        <small>{stepOutcome(node)}</small>
        {node?.iteration !== undefined && (
          <small>Item {(node.iteration_path ?? [node.iteration]).map(index => index + 1).join('.')}</small>
        )}
        {node?.session_id && node.profile && (
          <Button
            onClick={() => {
              const { session_id, profile } = node
              if (session_id && profile) {
                void openSession(session_id, profile).catch(report)
              }
            }}
            type="button"
          >
            Open session
          </Button>
        )}
      </div>
      {node?.error && <p role="alert">{node.error}</p>}
      {node?.output !== undefined && (
        <details>
          <summary>Output</summary>
          <pre>{JSON.stringify(node.output, null, 2)}</pre>
        </details>
      )}
    </>
  )
}

/** Let an operator inspect one completed iteration without rendering the whole archive at once. */
function LoopHistory({
  iterations,
  steps,
  report
}: {
  iterations: LoopIteration[]
  steps: Step[]
  report: (error: unknown) => void
}) {
  const { Select } = useWorkflowHost()
  const [selected, setSelected] = useState('0')
  const frame = iterations[Number(selected)]
  return (
    <details className="workflows-loop-history">
      <summary>Completed items ({iterations.length})</summary>
      <Select
        change={setSelected}
        label="Loop item to inspect"
        options={iterations.map(({ input }) => ({
          value: String(input.index),
          label: `Item ${input.index + 1} of ${input.count}`
        }))}
        value={selected}
      />
      {frame && (
        <>
          <details>
            <summary>Item data</summary>
            <pre>{JSON.stringify(frame.input.item, null, 2)}</pre>
          </details>
          <ul>
            {steps
              .filter(step => Object.hasOwn(frame.nodes, step.id))
              .map(step => (
                <li key={step.id}>
                  <StepResult node={frame.nodes[step.id]} report={report} step={step} />
                  {frame.loops?.[step.id]?.iterations.length ? (
                    <LoopHistory
                      iterations={frame.loops[step.id].iterations}
                      key={frame.input.index}
                      report={report}
                      steps={steps}
                    />
                  ) : null}
                </li>
              ))}
          </ul>
        </>
      )}
    </details>
  )
}
