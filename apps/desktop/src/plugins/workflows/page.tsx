import { useQuery, useQueryClient } from '@hermes/plugin-sdk'
import { useState } from 'react'

import { workflowRequest } from './api'
import { Canvas } from './canvas'
import { Inspector } from './inspector'
import { addStep, KIND_LABEL, newWorkflow, ports, position, type Run, type ScriptSource,
  type StepKind, type TestPin, type TestPins, type Workflow } from './model'
import { Connections } from './connections'
import { ExecutionControls } from './execution-controls'
import { RunPanel, useWorkflowRuns } from './run-panel'
import { StepTest } from './step-test'

interface PageProps { connection: string; profile: string }

/** Coordinate a local graph draft with saved definitions and run history for one owner. */
export function WorkflowPage({ connection, profile }: PageProps) {
  const request = workflowRequest(connection, profile)
  const queryClient = useQueryClient()
  const collectionKey = ['workflows', connection, profile]
  const collection = useQuery<Workflow[]>({
    queryKey: collectionKey,
    queryFn: () => request('')
  })
  const [draft, setDraft] = useState<Workflow | null>(null)
  const [selection, setSelection] = useState('trigger')
  const [kind, setKind] = useState<StepKind>('script')
  const [runId, setRunId] = useState('')
  const [payload, setPayload] = useState('{}')
  const [pins, setPins] = useState<TestPins>({})
  const [schedule, setSchedule] = useState('')
  const [error, setError] = useState('')
  const [testError, setTestError] = useState<{ through?: string; message: string }>()
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const scenario = draft?.scenario
  const step = scenario?.steps.find(item => item.id === selection)
  const saved = collection.data?.some(item => item.id === draft?.id)
  const runs = useWorkflowRuns(connection, profile, request, draft?.id, runId, step?.kind)

  const report = (failure: unknown) => setError(failure instanceof Error ? failure.message : String(failure))
  const choose = setSelection

  /** Switch drafts after confirming any unsaved edits and clear the previous run selection. */
  function open(workflow: Workflow | null) {
    if (dirty && !window.confirm('Discard unsaved workflow changes?')) return
    setDraft(workflow)
    choose(workflow?.scenario.steps[0]?.id ?? 'trigger')
    setRunId('')
    setPayload('{}')
    setPins({})
    setSchedule('')
    setDirty(false)
    setDeleting(false)
    setError('')
    setTestError(undefined)
    setNotice('')
  }

  /** Apply a draft edit and mark that version as unsaved. */
  function edit(update: (workflow: Workflow) => Workflow) {
    setDraft(value => value ? update(value) : value)
    setDirty(true)
    setNotice('')
  }

  /** Apply a canvas or inspector mutation to the draft scenario. */
  function graph(update: (scenario: Workflow['scenario']) => Workflow['scenario']) {
    edit(workflow => ({ ...workflow, scenario: update(workflow.scenario) }))
  }

  /** Show the progress and outcome of a user-initiated request. */
  async function perform(action: () => Promise<void>, onError = report) {
    setBusy(true)
    setError('')
    setNotice('')
    try { await action() } catch (failure) { onError(failure) } finally { setBusy(false) }
  }

  /** Persist the draft and publish the returned definition to the owner-scoped query cache. */
  async function save() {
    if (!draft) return
    const stored = await request<Workflow>('', 'PUT', draft)
    await queryClient.cancelQueries({ queryKey: collectionKey, exact: true })
    queryClient.setQueryData<Workflow[]>(collectionKey, prior =>
      [...(prior ?? []).filter(item => item.id !== stored.id), stored]
    )
    setDirty(false)
    setNotice('Workflow saved')
  }

  /** Execute the current editor snapshot, optionally stopping after the selected step. */
  async function runTest(through?: string) {
    if (!draft) return
    let data: unknown
    try { data = JSON.parse(payload) } catch { throw new Error('Test payload must be valid JSON.') }
    const run = await request<Run>(`/${draft.id}/test-runs`, 'POST', {
      document: dirty || !saved ? draft : undefined, payload: data, through, pins
    })
    setRunId(run.id)
  }

  /** Keep rejected test submissions beside the control that started them. */
  function test(through?: string) {
    setTestError(undefined)
    void perform(() => runTest(through), failure =>
      setTestError({ through, message: failure instanceof Error ? failure.message : String(failure) }))
  }

  /** Update the test fixture for one step without marking the published graph dirty. */
  function pinStep(id: string, pin?: TestPin) {
    setPins(prior => {
      const next = { ...prior }
      if (pin) next[id] = pin
      else delete next[id]
      return next
    })
  }

  /** Load a previous run's payload and any pins that still match the current draft. */
  function loadTestData(run: Run) {
    const compatible = Object.entries(run.test?.pins ?? {}).filter(([id, pin]) => {
      const current = scenario?.steps.find(item => item.id === id && item.kind !== 'trigger')
      return current && ports(current).includes(pin.port)
    })
    setPayload(JSON.stringify(run.payload, null, 2))
    setPins(Object.fromEntries(compatible))
    setTestError(undefined)
    setNotice('Run data loaded into the test editor')
  }

  return <main className="workflows-page">
    <header className="workflows-actions workflows-header">
      <div className="workflows-actions">
        <h1>Workflows</h1><small>{profile}</small>
      </div>
      <button className="workflows-primary" type="button" disabled={busy} onClick={() => open(newWorkflow())}>New workflow</button>
    </header>
    {collection.error && <p role="alert">{collection.error.message}</p>}
    {error && <p role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    <div className="workflows-grid">
      <nav aria-label="Saved workflows">
        {collection.data?.map(item => <button key={item.id} type="button" aria-pressed={item.id === draft?.id}
          disabled={busy} onClick={() => open(item)}>{item.name}</button>)}
      </nav>
      {draft && scenario && <section className="workflows-editor" aria-label="Workflow editor">
        <div className="workflows-definition">
          <div className="workflows-actions workflows-field-row">
            <label className="workflows-name">Workflow name
              <input value={draft.name} onChange={event => {
                const name = event.target.value
                edit(item => ({ ...item, name }))
              }} />
            </label>
            <div className="workflows-actions">
              <button className="workflows-primary" type="button" disabled={busy || (!dirty && saved)}
                onClick={() => void perform(save)}>Save</button>
              {saved && <button type="button" disabled={busy}
                onClick={() => setDeleting(!deleting)}>Delete workflow</button>}
              {deleting && <button className="workflows-danger" type="button" disabled={busy} onClick={() => void perform(async () => {
                await request(`/${draft.id}`, 'DELETE')
                setDraft(null)
                setDirty(false)
                setDeleting(false)
                await collection.refetch()
              })}>Confirm deletion</button>}
            </div>
          </div>
          <small>Workflow ID <code>{draft.id}</code></small>
        </div>
        <div className="workflows-actions workflows-steps">
          <select aria-label="Step type" value={kind} onChange={event => setKind(event.target.value as StepKind)}>
            {Object.entries(KIND_LABEL).filter(([type]) => type !== 'trigger').map(([type, label]) =>
              <option key={type} value={type}>{label}</option>)}
          </select>
          <button type="button" disabled={scenario.steps.length >= 80} onClick={() => {
            const next = addStep(kind, profile, scenario.steps.length)
            graph(value => ({ ...value, steps: [...value.steps, next] }))
            choose(next.id)
          }}>Add step</button>
          <button type="button" onClick={() => graph(value => ({
            ...value, steps: value.steps.map((item, index) => ({ ...item, position: position(index) }))
          }))}>Arrange steps</button>
        </div>
        <div className={step?.kind === 'script' ? 'workflows-graph workflows-script-layout' : 'workflows-graph'}>
          <Canvas scenario={scenario} selection={selection} choose={choose}
            run={runs.run}
            move={(id, at) => graph(value => ({ ...value, steps: value.steps.map(item => item.id === id ? { ...item, position: at } : item) }))} />
          {step && <Inspector key={`${draft.id}:${step.id}`} step={step} busy={busy} save={() => void perform(save)}
            edges={scenario.edges} exampleRun={runs.example} testPayload={payload} pins={pins}
            importScript={() => void perform(async () => {
              const code = await request<ScriptSource>(`/${draft.id}/scripts/${step.id}`)
              graph(value => ({
                ...value, steps: value.steps.map(item => item.id === step.id
                  ? { ...item, config: { title: item.config.title, ...code } }
                  : item)
              }))
            })}
            change={config => graph(value => ({
              ...value, steps: value.steps.map(item => item.id === step.id ? { ...item, config } : item)
            }))} remove={() => {
            pinStep(step.id)
            graph(value => ({ ...value, steps: value.steps.filter(item => item.id !== step.id),
              edges: value.edges.filter(edge => edge.source !== step.id && edge.target !== step.id) }))
            choose(scenario.steps.find(item => item.kind === 'trigger')!.id)
          }} />}
        </div>
        {step && <StepTest key={`${draft.id}:${step.id}`} step={step} run={runs.run}
          pin={Object.hasOwn(pins, step.id) ? pins[step.id] : undefined} disabled={busy}
          error={testError?.through === step.id ? testError.message : undefined}
          test={() => test(step.id)} changePin={pin => pinStep(step.id, pin)} />}
        {step && <Connections key={step.id} step={step} scenario={scenario} change={edges =>
          graph(value => ({ ...value, edges }))
        } />}
        <ExecutionControls payload={payload} setPayload={setPayload} pinCount={Object.keys(pins).length}
          testError={testError?.through === undefined ? testError?.message : undefined} test={() => test()} busy={busy}
          schedule={saved ? { expression: schedule, change: setSchedule, dirty, create: () => void perform(async () => {
              const job = await request<{ name: string }>(`/${draft.id}/schedule`, 'POST', { schedule })
              setSchedule('')
              setNotice(`Created scheduled job “${job.name}”`)
          }) } : undefined} />
        <RunPanel connection={connection} history={runs.history} request={request}
          runId={runId} run={runs.run} runError={runs.runError} refresh={runs.refresh} select={setRunId}
          loadTestData={loadTestData} report={report} />
      </section>}
    </div>
    {!draft && !collection.isPending && <p>Select a saved workflow or create one.</p>}
  </main>
}
