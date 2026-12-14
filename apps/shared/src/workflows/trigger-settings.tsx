import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { useWorkflowHost, type WorkflowRequest } from './host'
import type { Step, StepConfig } from './model'

interface ScheduleJob {
  id: string
  enabled: boolean
  schedule_display: string
  matches: boolean
}

interface TriggerSettingsProps {
  workflow: string
  step: Step
  profile: string
  connection: string
  stepSaved: boolean
  dirty: boolean
  busy: boolean
  request: WorkflowRequest
  change: (config: StepConfig) => void
}

/** Keep a saved cron expression in sync with its own job in Scheduled Jobs. */
function ScheduleTriggerSettings({
  workflow,
  step,
  profile,
  connection,
  stepSaved,
  dirty,
  busy,
  request,
  change
}: TriggerSettingsProps) {
  const path = `/${workflow}/schedule/${step.id}`
  const status = useQuery<ScheduleJob | null>({
    queryKey: ['workflows', connection, profile, 'schedule', workflow, step.id],
    enabled: stepSaved,
    queryFn: () => request(path),
    refetchOnWindowFocus: true
  })
  const { Button, Input, notify } = useWorkflowHost()
  const [applying, setApplying] = useState(false)
  const [error, setError] = useState('')
  const expression = step.config.schedule ?? ''
  const installed = status.data

  /** Apply only a saved schedule without replacing the linked job. */
  async function apply() {
    setApplying(true)
    setError('')
    try {
      await request(path, 'PUT')
      await status.refetch()
      notify('Schedule applied')
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure))
    } finally {
      setApplying(false)
    }
  }

  return (
    <section aria-label="Schedule trigger settings" className="workflows-panel">
      <label>
        Cron schedule
        <Input
          disabled={applying}
          onChange={event => change({ ...step.config, schedule: event.target.value })}
          placeholder="0 9 * * *"
          value={expression}
        />
      </label>
      {installed && (
        <small>
          In Scheduled Jobs · {installed.schedule_display} · {installed.enabled ? 'Enabled' : 'Paused'}
        </small>
      )}
      {(!stepSaved || dirty) && <small>Save the workflow to apply this schedule.</small>}
      {(error || status.error) && <p role="alert">{error || status.error?.message}</p>}
      <Button
        disabled={busy || applying || dirty || !stepSaved || !expression.trim() || installed?.matches}
        onClick={() => void apply()}
        type="button"
      >
        {installed ? 'Update schedule' : 'Apply schedule'}
      </Button>
    </section>
  )
}

/** Name the signed gateway route that delivers events to one workflow entry. */
export function TriggerSettings(props: TriggerSettingsProps) {
  const { Input } = useWorkflowHost()
  const { workflow, step, profile, change } = props
  if (step.kind === 'schedule') {
    return <ScheduleTriggerSettings {...props} />
  }
  if (step.kind !== 'webhook') {
    return null
  }
  const route = step.config.route ?? ''
  const prefix = profile === 'default' ? '' : `/p/${profile}`
  return (
    <section aria-label="Webhook trigger settings" className="workflows-panel">
      <label>
        Webhook route
        <Input
          onChange={event => change({ ...step.config, route: event.target.value })}
          placeholder="intake"
          spellCheck={false}
          value={route}
        />
      </label>
      <small>Match the name of a signed gateway route configured for this workflow.</small>
      <dl>
        <dt>Workflow ID</dt>
        <dd>
          <code>{workflow}</code>
        </dd>
        <dt>Endpoint path</dt>
        <dd>
          <code>
            {prefix}/webhooks/{route || 'route'}
          </code>
        </dd>
      </dl>
    </section>
  )
}
