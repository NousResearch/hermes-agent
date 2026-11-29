import { useQuery, useQueryClient } from '@hermes/plugin-sdk'
import { useState } from 'react'

import { workflowRequest } from './api'
import { Canvas } from './canvas'
import { Inspector } from './inspector'
import { addStep, KIND_LABEL, newWorkflow, position, type Run, type ScriptSource, type StepKind, type Workflow } from './model'
import { Connections } from './connections'
import { RunPanel } from './run-panel'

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
  const [schedule, setSchedule] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const scenario = draft?.scenario
  const step = scenario?.steps.find(item => item.id === selection)
  const saved = collection.data?.some(item => item.id === draft?.id)

  const report = (failure: unknown) => setError(failure instanceof Error ? failure.message : String(failure))
  const choose = setSelection

  /** Switch drafts after confirming any unsaved edits and clear the previous run selection. */
  function open(workflow: Workflow | null) {
    if (dirty && !window.confirm('Discard unsaved workflow changes?')) return
    setDraft(workflow)
    choose(workflow?.scenario.steps[0]?.id ?? 'trigger')
    setRunId('')
    setDirty(false)
    setDeleting(false)
    setError('')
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
  async function perform(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    setNotice('')
    try { await action() } catch (failure) { report(failure) } finally { setBusy(false) }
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
            move={(id, at) => graph(value => ({ ...value, steps: value.steps.map(item => item.id === id ? { ...item, position: at } : item) }))} />
          {step && <Inspector key={`${draft.id}:${step.id}`} step={step} busy={busy} save={() => void perform(save)}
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
            graph(value => ({ ...value, steps: value.steps.filter(item => item.id !== step.id),
              edges: value.edges.filter(edge => edge.source !== step.id && edge.target !== step.id) }))
            choose(scenario.steps.find(item => item.kind === 'trigger')!.id)
          }} />}
        </div>
        {step && <Connections key={step.id} step={step} scenario={scenario} change={edges =>
          graph(value => ({ ...value, edges }))
        } />}
        {saved && <>
          <div className="workflows-execution">
            <div className="workflows-panel workflows-launch">
              <label>Test payload (JSON)
                <textarea rows={2} value={payload} onChange={event => setPayload(event.target.value)} />
              </label>
              <button className="workflows-primary" type="button" disabled={busy || dirty} onClick={() => void perform(async () => {
                const run = await request<Run>(`/${draft.id}/runs`, 'POST', { payload: JSON.parse(payload) })
                setRunId(run.id)
              })}>Run workflow</button>
            </div>
            <div className="workflows-panel workflows-launch">
              <label>Schedule
                <input placeholder="0 9 * * *" value={schedule} onChange={event => setSchedule(event.target.value)} />
              </label>
              <button type="button" disabled={busy || dirty || !schedule.trim()} onClick={() => void perform(async () => {
                const job = await request<{ name: string }>(`/${draft.id}/schedule`, 'POST', { schedule })
                setSchedule('')
                setNotice(`Created scheduled job “${job.name}”`)
              })}>Create scheduled job</button>
            </div>
          </div>
          <RunPanel connection={connection} profile={profile} workflow={draft.id} request={request}
            runId={runId} select={setRunId} report={report} />
        </>}
      </section>}
    </div>
    {!draft && !collection.isPending && <p>Select a saved workflow or create one.</p>}
  </main>
}
