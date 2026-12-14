import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState } from 'react'

import { Canvas } from './canvas'
import type { AddableStep } from './canvas-dock'
import { Connections } from './connections'
import { type EditOptions, stepEditOptions, useDraftHistory } from './draft-history'
import { WorkflowTestControls } from './execution-controls'
import { useWorkflowHost } from './host'
import { Inspector } from './inspector'
import {
  addStep,
  canConnect,
  compatibleTestPins,
  type Edge,
  isTrigger,
  newWorkflow,
  ports,
  type Position,
  type Run,
  type ScriptSource,
  type StepConfig,
  stepTitle,
  testEntry,
  type TestPin,
  type TestPins,
  type Workflow
} from './model'
import { type PluginBlock, PluginBlocks, useBlockCatalog } from './plugin-blocks'
import { RunPanel, useWorkflowRuns } from './run-panel'
import { StepTest } from './step-test'
import { StepTrayTabs, type TrayPanel, WorkflowTray } from './tray'
import { TriggerSettings } from './trigger-settings'
import { WorkflowHeader } from './workflow-header'

interface PageProps {
  connection: string
  profile: string
  workflowId?: string
  showTitle?: boolean
}

/** Coordinate a local graph draft with saved definitions and run history for one owner. */
export function WorkflowPage({ connection, profile, workflowId, showTitle = true }: PageProps) {
  const { request, notify } = useWorkflowHost()
  const queryClient = useQueryClient()
  const blocks = useBlockCatalog(connection, profile)
  const collectionKey = ['workflows', connection, profile]
  const collection = useQuery<Workflow[]>({
    queryKey: collectionKey,
    queryFn: () => request('')
  })
  const [busy, setBusy] = useState(false)
  const { history, root, commands, dirty, openDraft, markSaved, edit } = useDraftHistory(busy)
  const { draft } = history
  const [selection, setSelection] = useState('trigger')
  const [panel, setPanel] = useState<TrayPanel | null>(null)
  const [runId, setRunId] = useState('')
  const [payload, setPayload] = useState('{}')
  const [testPins, setPins] = useState<TestPins>({})
  const [testTrigger, setTestTrigger] = useState('')
  const [error, setError] = useState('')
  const [testError, setTestError] = useState<{ through?: string; message: string }>()
  const scenario = draft?.scenario
  const step = scenario?.steps.find(item => item.id === selection)
  const visiblePanel = panel === 'step' && !step ? null : panel
  const pins = useMemo(() => compatibleTestPins(scenario?.steps ?? [], testPins), [scenario?.steps, testPins])
  const saved = collection.data?.find(item => item.id === draft?.id)
  const triggers = scenario?.steps.filter(item => isTrigger(item.kind)) ?? []
  const startAt = testEntry(triggers, testTrigger)
  const runs = useWorkflowRuns(connection, profile, request, draft?.id, runId, step?.kind)

  const deepLinkOpened = useRef(false)
  useEffect(() => {
    if (deepLinkOpened.current || !workflowId) {
      return
    }
    const target = collection.data?.find(item => item.id === workflowId)
    if (!target) {
      return
    }
    deepLinkOpened.current = true
    openDraft(target)
    setSelection(target.scenario.steps[0]?.id ?? 'trigger')
  }, [collection.data, openDraft, workflowId])

  const report = (failure: unknown) => setError(failure instanceof Error ? failure.message : String(failure))
  /** Select a node and reveal its settings over the canvas. */
  function inspect(id: string) {
    setSelection(id)
    setPanel('step')
  }

  /** Switch drafts after confirming any unsaved edits and clear the previous run selection. */
  function open(workflow: Workflow | null) {
    if (dirty && !window.confirm('Discard unsaved workflow changes?')) {
      return
    }
    openDraft(workflow)
    setSelection(workflow?.scenario.steps[0]?.id ?? 'trigger')
    setPanel(null)
    setRunId('')
    setPayload('{}')
    setPins({})
    setTestTrigger('')
    setError('')
    setTestError(undefined)
  }

  /** Apply a canvas or inspector mutation to the draft scenario. */
  function graph(update: (scenario: Workflow['scenario']) => Workflow['scenario'], options?: EditOptions) {
    edit(workflow => {
      const next = update(workflow.scenario)
      return next === workflow.scenario ? workflow : { ...workflow, scenario: next }
    }, options)
  }

  /** Show the progress and outcome of a user-initiated request. */
  async function perform(action: () => Promise<void>, onError = report) {
    setBusy(true)
    setError('')
    try {
      await action()
    } catch (failure) {
      onError(failure)
    } finally {
      setBusy(false)
    }
  }

  /** Persist the draft and publish the returned definition to the owner-scoped query cache. */
  async function save() {
    if (!draft) {
      return
    }
    const stored = await request<Workflow>('', 'PUT', draft)
    await queryClient.cancelQueries({ queryKey: collectionKey, exact: true })
    queryClient.setQueryData<Workflow[]>(collectionKey, prior => [
      ...(prior ?? []).filter(item => item.id !== stored.id),
      stored
    ])
    markSaved(draft)
    notify('Workflow saved')
  }

  /** Execute the current editor snapshot, optionally stopping after the selected step. */
  async function runTest(through?: string) {
    if (!draft) {
      return
    }
    let data: unknown
    try {
      data = JSON.parse(payload)
    } catch {
      throw new Error('Test payload must be valid JSON.')
    }
    const run = await request<Run>(`/${draft.id}/test-runs`, 'POST', {
      document: dirty || !saved ? draft : undefined,
      payload: data,
      through,
      pins,
      ...(!through && triggers.length > 1 && startAt ? { trigger: startAt } : {})
    })
    setRunId(run.id)
  }

  /** Keep rejected test submissions beside the control that started them. */
  function test(through?: string) {
    setTestError(undefined)
    void perform(
      () => runTest(through),
      failure => setTestError({ through, message: failure instanceof Error ? failure.message : String(failure) })
    )
  }

  /** Update the test fixture for one step without marking the published graph dirty. */
  function pinStep(id: string, pin?: TestPin) {
    setPins(prior => {
      const next = { ...prior }
      if (pin) {
        next[id] = pin
      } else {
        delete next[id]
      }
      return next
    })
  }

  /** Load a previous run's payload and any pins that still match the current draft. */
  function loadTestData(run: Run) {
    setPayload(JSON.stringify(run.payload, null, 2))
    setPins(compatibleTestPins(scenario?.steps ?? [], run.test?.pins ?? {}))
    setTestTrigger(run.trigger ?? '')
    setTestError(undefined)
    notify('Run data loaded into the test editor')
    setPanel('test')
  }

  /** Create a step at a drop point or the next layout position. */
  function add(kind: AddableStep | PluginBlock, at?: Position) {
    if (!scenario || scenario.steps.length >= 80) {
      return
    }
    const step = addStep(typeof kind === 'string' ? kind : kind.kind, profile, scenario.steps.length)

    if (typeof kind !== 'string') {
      step.config = { title: kind.title, block: kind.block, version: kind.version }
    }
    graph(value => ({ ...value, steps: [...value.steps, { ...step, position: at ?? step.position }] }))
    if (at) {
      setSelection(step.id)
    } else {
      inspect(step.id)
    }
  }

  /** Add a connection only when its endpoints and direction make a valid DAG edge. */
  function connect(edge: Edge) {
    if (!scenario || !canConnect(scenario.edges, edge)) {
      setError('This connection already exists or would create a cycle.')
      return
    }
    setError('')
    graph(value => ({ ...value, edges: [...value.edges, edge] }))
  }

  /** Update the selected step through the same undo history as canvas edits. */
  function configure(config: StepConfig) {
    if (!step) {
      return
    }
    const outlets = step.kind === 'loop' ? ports({ ...step, config }) : undefined
    graph(
      value => ({
        ...value,
        steps: value.steps.map(item => (item.id === step.id ? { ...item, config } : item)),
        edges: outlets
          ? value.edges.filter(edge => edge.source !== step.id || outlets.includes(edge.sourceHandle))
          : value.edges
      }),
      stepEditOptions(step, config)
    )
  }

  /** Remove a node and its edges, then close the inspector. */
  function removeStep() {
    if (!step || (isTrigger(step.kind) && triggers.length === 1)) {
      return
    }
    graph(value => ({
      ...value,
      steps: value.steps.filter(item => item.id !== step.id),
      edges: value.edges.filter(edge => edge.source !== step.id && edge.target !== step.id)
    }))
    setSelection(triggers.find(item => item.id !== step.id)?.id ?? '')
    setPanel(null)
  }

  return (
    <main className="workflows-page" ref={root}>
      <WorkflowHeader
        busy={busy}
        create={() => open(newWorkflow())}
        dirty={dirty}
        draft={draft}
        name={name => edit(item => (item.name === name ? item : { ...item, name }), { group: 'name' })}
        open={open}
        options={collection.data ?? []}
        panel={visiblePanel}
        remove={() =>
          void perform(async () => {
            await request(`/${draft!.id}`, 'DELETE')
            openDraft(null)
            await collection.refetch()
          })
        }
        save={() => void perform(save)}
        saved={Boolean(saved)}
        showTitle={showTitle}
        toggle={item => setPanel(panel === item ? null : item)}
      />
      {collection.error && <p role="alert">{collection.error.message}</p>}
      {error && <p role="alert">{error}</p>}
      <PluginBlocks.Provider value={blocks}>
        {draft && scenario ? (
          <section aria-label="Workflow editor" className="workflows-stage">
            <Canvas
              add={add}
              choose={inspect}
              connect={connect}
              format={next => graph(() => next, { reframe: true })}
              frameRevision={history.frameRevision}
              history={commands}
              key={draft.id}
              move={(id, at) =>
                graph(value => ({
                  ...value,
                  steps: value.steps.map(item => (item.id === id ? { ...item, position: at } : item))
                }))
              }
              run={runs.run}
              scenario={scenario}
              selection={selection}
            />
            <WorkflowTray
              close={() => setPanel(null)}
              panel={visiblePanel}
              stepTitle={panel === 'step' && step ? stepTitle(step) : undefined}
            >
              {panel === 'step' && step && (
                <StepTrayTabs
                  connections={
                    <Connections
                      change={edges => graph(value => ({ ...value, edges }))}
                      scenario={scenario}
                      step={step}
                    />
                  }
                  key={`${draft.id}:${step.id}`}
                  settings={
                    <Inspector
                      busy={busy}
                      change={configure}
                      connection={connection}
                      edges={scenario.edges}
                      exampleRun={runs.example}
                      importScript={() =>
                        void perform(async () => {
                          const code = await request<ScriptSource>(`/${draft.id}/scripts/${step.id}`)
                          graph(value => ({
                            ...value,
                            steps: value.steps.map(item =>
                              item.id === step.id ? { ...item, config: { title: item.config.title, ...code } } : item
                            )
                          }))
                        })
                      }
                      pins={pins}
                      profile={profile}
                      remove={triggers.length > 1 || !isTrigger(step.kind) ? removeStep : undefined}
                      save={() => void perform(save)}
                      sourceRevision={history.sourceRevision}
                      step={step}
                      steps={scenario.steps}
                      testPayload={payload}
                      triggerSettings={
                        <TriggerSettings
                          busy={busy}
                          change={configure}
                          connection={connection}
                          dirty={dirty}
                          profile={profile}
                          request={request}
                          step={step}
                          stepSaved={Boolean(saved?.scenario.steps.some(item => item.id === step.id))}
                          workflow={draft.id}
                        />
                      }
                    />
                  }
                  test={
                    <StepTest
                      changePin={pin => pinStep(step.id, pin)}
                      disabled={busy}
                      error={testError?.through === step.id ? testError.message : undefined}
                      pin={Object.hasOwn(pins, step.id) ? pins[step.id] : undefined}
                      run={runs.run}
                      step={step}
                      test={() => test(step.id)}
                    />
                  }
                />
              )}
              {panel === 'test' && (
                <WorkflowTestControls
                  busy={busy}
                  changeTrigger={setTestTrigger}
                  payload={payload}
                  pinCount={Object.keys(pins).length}
                  setPayload={setPayload}
                  test={() => test()}
                  testError={testError?.through === undefined ? testError?.message : undefined}
                  trigger={startAt}
                  triggers={triggers}
                />
              )}
              {panel === 'history' && (
                <RunPanel
                  history={runs.history}
                  loadTestData={loadTestData}
                  refresh={runs.refresh}
                  report={report}
                  request={request}
                  run={runs.run}
                  runError={runs.runError}
                  runId={runId}
                  select={setRunId}
                />
              )}
            </WorkflowTray>
          </section>
        ) : (
          <p className="workflows-empty">Select a saved workflow or create one.</p>
        )}
      </PluginBlocks.Provider>
    </main>
  )
}
