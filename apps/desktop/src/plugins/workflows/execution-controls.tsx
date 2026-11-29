interface ExecutionControlsProps {
  payload: string
  setPayload: (payload: string) => void
  pinCount: number
  testError?: string
  test: () => void
  busy: boolean
  schedule?: {
    expression: string
    change: (expression: string) => void
    create: () => void
    dirty: boolean
  }
}

/** Provide fixtures for a full editor test and schedule the saved definition separately. */
export function ExecutionControls({ payload, setPayload, pinCount, testError, test, busy, schedule }: ExecutionControlsProps) {
  return <div className="workflows-execution">
    <section className="workflows-panel workflows-launch" aria-label="Workflow testing">
      <h2>Test workflow</h2>
      <div className="workflows-test-fields">
        <label>Test payload (JSON)
          <textarea rows={3} value={payload} spellCheck={false} onChange={event => setPayload(event.target.value)} />
        </label>
        <small>Unpinned steps execute normally.</small>
        {testError && <p role="alert">{testError}</p>}
      </div>
      <div className="workflows-actions workflows-test-actions">
        {pinCount > 0 && <small>{pinCount} pinned {pinCount === 1 ? 'output' : 'outputs'}</small>}
        <button className="workflows-primary" type="button" disabled={busy} onClick={test}>Run workflow test</button>
      </div>
    </section>
    {schedule && <section className="workflows-panel workflows-launch" aria-label="Workflow schedule">
      <h2>Schedule workflow</h2>
      <label>Schedule
        <input placeholder="0 9 * * *" value={schedule.expression} onChange={event => schedule.change(event.target.value)} />
      </label>
      <button type="button" disabled={busy || schedule.dirty || !schedule.expression.trim()}
        onClick={schedule.create}>Create scheduled job</button>
    </section>}
  </div>
}
