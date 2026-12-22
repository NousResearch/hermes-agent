import { useWorkflowHost } from './host'
import { type Step, stepTitle } from './model'

interface TestControlsProps {
  payload: string
  setPayload: (payload: string) => void
  pinCount: number
  testError?: string
  test: () => void
  busy: boolean
  triggers: Step[]
  trigger: string
  changeTrigger: (id: string) => void
}

/** Collect fixtures and the starting node for an editor test. */
export function WorkflowTestControls({
  payload,
  setPayload,
  pinCount,
  testError,
  test,
  busy,
  triggers,
  trigger,
  changeTrigger
}: TestControlsProps) {
  const { Button, Select, Textarea } = useWorkflowHost()
  return (
    <section aria-label="Workflow testing" className="workflows-panel">
      {triggers.length > 1 && (
        <div className="workflows-field">
          <span>Start at</span>
          <Select
            change={changeTrigger}
            label="Start at"
            options={triggers.map(step => ({ value: step.id, label: stepTitle(step) }))}
            placeholder="Choose a trigger"
            value={trigger}
          />
        </div>
      )}
      <label>
        Test payload (JSON)
        <Textarea onChange={event => setPayload(event.target.value)} rows={8} spellCheck={false} value={payload} />
      </label>
      <small>Unpinned steps execute normally.</small>
      {testError && <p role="alert">{testError}</p>}
      <div className="workflows-actions workflows-test-actions">
        {pinCount > 0 && (
          <small>
            {pinCount} pinned {pinCount === 1 ? 'output' : 'outputs'}
          </small>
        )}
        <Button disabled={busy || (triggers.length > 1 && !trigger)} onClick={test} tone="primary" type="button">
          Run workflow test
        </Button>
      </div>
    </section>
  )
}
