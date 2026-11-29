import { stepTitle, type Step } from './model'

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
  return <section className="workflows-panel" aria-label="Workflow testing">
    {triggers.length > 1 && <label>Start at
      <select value={trigger} onChange={event => changeTrigger(event.target.value)}>
        <option value="">Choose a trigger</option>
        {triggers.map(step => <option key={step.id} value={step.id}>{stepTitle(step)}</option>)}
      </select>
    </label>}
    <label>Test payload (JSON)
      <textarea rows={8} value={payload} spellCheck={false} onChange={event => setPayload(event.target.value)} />
    </label>
    <small>Unpinned steps execute normally.</small>
    {testError && <p role="alert">{testError}</p>}
    <div className="workflows-actions workflows-test-actions">
      {pinCount > 0 && <small>{pinCount} pinned {pinCount === 1 ? 'output' : 'outputs'}</small>}
      <button className="workflows-primary" type="button" disabled={busy || (triggers.length > 1 && !trigger)}
        onClick={test}>Run workflow test</button>
    </div>
  </section>
}
