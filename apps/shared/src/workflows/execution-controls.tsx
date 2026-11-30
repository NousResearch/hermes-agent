import { stepTitle, type Step } from './model'

import { useWorkflowHost } from './host'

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
export function WorkflowTestControls({ payload, setPayload, pinCount, testError, test, busy,
  triggers, trigger, changeTrigger }: TestControlsProps) {
  const { Button, Select, Textarea } = useWorkflowHost()
  return <section className="workflows-panel" aria-label="Workflow testing">
    {triggers.length > 1 && <div className="workflows-field"><span>Start at</span>
      <Select label="Start at" value={trigger} placeholder="Choose a trigger" change={changeTrigger}
        options={triggers.map(step => ({ value: step.id, label: stepTitle(step) }))} />
    </div>}
    <label>Test payload (JSON)
      <Textarea rows={8} value={payload} spellCheck={false} onChange={event => setPayload(event.target.value)} />
    </label>
    <small>Unpinned steps execute normally.</small>
    {testError && <p role="alert">{testError}</p>}
    <div className="workflows-actions workflows-test-actions">
      {pinCount > 0 && <small>{pinCount} pinned {pinCount === 1 ? 'output' : 'outputs'}</small>}
      <Button tone="primary" type="button" disabled={busy || (triggers.length > 1 && !trigger)}
        onClick={test}>Run workflow test</Button>
    </div>
  </section>
}
