interface TestControlsProps {
  payload: string
  setPayload: (payload: string) => void
  pinCount: number
  testError?: string
  test: () => void
  busy: boolean
}

/** Collect fixtures for a full editor test. */
export function WorkflowTestControls({ payload, setPayload, pinCount, testError, test, busy }: TestControlsProps) {
  return <section className="workflows-panel" aria-label="Workflow testing">
    <label>Test payload (JSON)
      <textarea rows={8} value={payload} spellCheck={false} onChange={event => setPayload(event.target.value)} />
    </label>
    <small>Unpinned steps execute normally.</small>
    {testError && <p role="alert">{testError}</p>}
    <div className="workflows-actions workflows-test-actions">
      {pinCount > 0 && <small>{pinCount} pinned {pinCount === 1 ? 'output' : 'outputs'}</small>}
      <button className="workflows-primary" type="button" disabled={busy} onClick={test}>Run workflow test</button>
    </div>
  </section>
}

interface ScheduleControlsProps {
  expression: string
  change: (expression: string) => void
  create: () => void
  unavailable: boolean
}

/** Create a scheduled job for a saved workflow definition. */
export function WorkflowScheduleControls({ expression, change, create, unavailable }: ScheduleControlsProps) {
  return <section className="workflows-panel" aria-label="Workflow schedule">
    <label>Schedule
      <input placeholder="0 9 * * *" value={expression} onChange={event => change(event.target.value)} />
    </label>
    {unavailable && <small>Save the workflow to schedule it.</small>}
    <button type="button" disabled={unavailable || !expression.trim()} onClick={create}>Create scheduled job</button>
  </section>
}
