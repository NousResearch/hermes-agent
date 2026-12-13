import { type ReactNode, useEffect, useId, useMemo, useState } from 'react'

import { AgentSettings } from './agent-settings'
import { conditionPaths } from './condition-paths'
import { useWorkflowHost } from './host'
import { type Edge, type LoopMode, type Operator, type Predicate, type Run, type Step, type StepConfig, type SwitchCase, type TestPins } from './model'
import { BlockInspector, useBlockFields } from './plugin-blocks'
import { ScriptEditor } from './script-editor'

interface InspectorProps {
  steps: Step[]
  step: Step
  triggerSettings: ReactNode
  connection: string
  profile: string
  edges: Edge[]
  exampleRun?: Run
  testPayload: string
  pins: TestPins
  change: (config: StepConfig) => void
  remove?: () => void
  importScript: () => void
  save: () => void
  busy: boolean
  sourceRevision: number
}

type PathOptions = { paths: string[]; types: Map<string, string> }

/** Offer example paths while leaving expressions editable as plain text. */
function DataPath({ value, change, options, label = 'Data path' }: {
  value: string; change: (next: string) => void; options: PathOptions; label?: string
}) {
  const { Combobox: ComboboxInput } = useWorkflowHost()
  const field = useId()
  return <div className="workflows-path-field">
    <label htmlFor={field}>{label}</label>
    <ComboboxInput id={field} value={value} placeholder="inputs.step-id.field" onChange={change} browseOnFocus
      options={options.paths} renderOption={path => <span className="flex min-w-0 items-center gap-2">
        <code className="truncate" title={path}>{path}</code>
        <span className="shrink-0 text-(--ui-text-tertiary)">{options.types.get(path)}</span>
      </span>} />
  </div>
}

/** Keep intermediate typing in the field and pass parsed JSON values to the draft. */
function JsonValue({ value, change }: { value: unknown; change: (value: unknown) => void }) {
  const { Input } = useWorkflowHost()
  const text = JSON.stringify(value ?? null)
  const [draft, setDraft] = useState(text)
  const [valid, setValid] = useState(true)
  useEffect(() => { setDraft(text); setValid(true) }, [text])
  return <label>JSON value
    <Input value={draft} aria-invalid={!valid} onChange={event => {
      const next = event.target.value
      setDraft(next)
      try { change(JSON.parse(next)); setValid(true) } catch { setValid(false) }
    }} />
    {!valid && <small role="alert">Enter a valid JSON value.</small>}
  </label>
}

/** Edit the path, operator, and comparison value shared by conditional steps. */
function Condition({ predicate, change, options }: {
  predicate: Partial<Predicate>; change: (value: Partial<Predicate>) => void; options: PathOptions
}) {
  const { Select } = useWorkflowHost()
  return <>
    <DataPath value={predicate.path ?? ''} change={path => change({ ...predicate, path })} options={options} />
    <div className="workflows-field"><span>Operator</span>
      <Select label="Operator" value={predicate.op ?? 'eq'} change={value => change({ ...predicate, op: value as Operator })}
        options={[{ value: 'eq', label: 'Equals' }, { value: 'ne', label: 'Does not equal' },
          { value: 'gt', label: 'Greater than' }, { value: 'gte', label: 'At least' },
          { value: 'lt', label: 'Less than' }, { value: 'lte', label: 'At most' },
          { value: 'exists', label: 'Exists' }, { value: 'missing', label: 'Is missing' }]} />
    </div>
    {predicate.op !== 'exists' && predicate.op !== 'missing' &&
      <JsonValue value={predicate.value} change={value => change({ ...predicate, value })} />}
  </>
}

/** Edit Switch cases in the same order the gateway will evaluate them. */
function Cases({ cases, change, options }: { cases: SwitchCase[]; change: (value: SwitchCase[]) => void; options: PathOptions }) {
  const { Button, Input } = useWorkflowHost()
  const update = (index: number, value: SwitchCase) => change(cases.map((item, i) => i === index ? value : item))
  return <>
    {cases.map((rule, index) => <fieldset key={index}>
      <legend>Case {index + 1}</legend>
      <label>Output name<Input value={rule.id} onChange={event => update(index, { ...rule, id: event.target.value })} /></label>
      <Condition predicate={rule} change={value => update(index, { ...rule, ...value })} options={options} />
      {cases.length > 1 && <Button type="button" onClick={() => change(cases.filter((_, i) => i !== index))}>Remove case</Button>}
    </fieldset>)}
    <Button type="button" disabled={cases.length >= 20} onClick={() => change([
      ...cases, { id: `case-${crypto.randomUUID().slice(0, 8)}`, path: 'payload.type', op: 'eq', value: '' }
    ])}>Add case</Button>
  </>
}

const LOOP_CONDITION: Predicate = { path: 'payload.success', op: 'eq', value: true }

/** Configure an array loop, fixed count, or bounded condition without changing the node ID. */
function LoopSettings({ step, change, options }: {
  step: Step; change: (next: StepConfig) => void; options: PathOptions
}) {
  const { Input, Select } = useWorkflowHost()
  const { config, id } = step
  const mode = config.mode ?? 'list'
  const condition = config.condition

  /** Keep only fields accepted by the new mode. */
  function selectMode(value: string) {
    const next = value as LoopMode
    if (next === mode) return
    const { title } = config
    if (next === 'list') change({ title, path: 'payload.items', max_items: 100 })
    else change({ title, mode: next, max_attempts: config.max_attempts ?? 5,
      ...(next === 'while' ? { condition: { ...LOOP_CONDITION, path: 'payload.continue' } } : {}) })
  }

  return <>
    <div className="workflows-field"><span>Loop mode</span>
      <Select label="Loop mode" value={mode} change={selectMode} options={[
        { value: 'list', label: 'For each item' }, { value: 'count', label: 'Count or retry' },
        { value: 'while', label: 'While condition is true' }
      ]} />
    </div>
    {mode === 'list' ? <>
      <DataPath label="Array path" value={config.path ?? ''} change={path => change({ ...config, path })} options={options} />
      <label>Maximum items<Input type="number" min={1} max={100} value={config.max_items ?? 100}
        onChange={event => change({ ...config, max_items: Number(event.target.value) })} /></label>
      <small>Connect Item to repeat steps for <code>outputs.{id}.item</code>. Done returns the ordered results.</small>
    </> : <>
      <label>Maximum attempts<Input type="number" min={1} max={100} value={config.max_attempts ?? 5}
        onChange={event => change({ ...config, max_attempts: Number(event.target.value) })} /></label>
      {mode === 'count' && <div className="workflows-field"><span>Finish when</span>
        <Select label="Finish when" value={condition ? 'condition' : 'count'} change={value => {
          const { condition, ...rest } = config
          change(value === 'condition' ? { ...rest, condition: condition ?? LOOP_CONDITION } : rest)
        }} options={[{ value: 'count', label: 'All attempts complete' }, { value: 'condition', label: 'Success condition matches' }]} />
      </div>}
      {condition && <fieldset>
        <legend>{mode === 'while' ? 'Continue condition' : 'Success condition'}</legend>
        <Condition predicate={condition} change={next => change({ ...config, condition: { ...condition, ...next } })} options={options} />
        <small>{mode === 'while' ? 'Success runs when the condition becomes false.' : 'Success runs when the condition matches.'}
          {' '}Exhausted runs when the limit is reached first.</small>
      </fieldset>}
      <small>Item starts each attempt. Later attempts can read <code>outputs.{id}.previous.outputs</code>.</small>
    </>}
  </>
}

/** Select the configuration controls for the current step kind. */
export function Inspector({ steps, step, triggerSettings, connection, profile, edges, exampleRun, testPayload, pins, change, remove, importScript,
  save, busy, sourceRevision }: InspectorProps) {
  const { Button, Input, Textarea } = useWorkflowHost()
  const config = step.config
  const schemas = useBlockFields(steps)
  const listLoop = step.kind === 'loop' && (config.mode ?? 'list') === 'list'
  const conditionalLoop = step.kind === 'loop' && !listLoop && Boolean(config.condition)
  const options = useMemo(() => {
    const types = step.kind === 'if' || step.kind === 'switch' || step.kind === 'loop'
      ? conditionPaths(edges, step.id, testPayload, pins, exampleRun, listLoop, conditionalLoop, schemas) : new Map<string, string>()
    return { types, paths: [...types.keys()] }
  }, [step.kind, step.id, edges, testPayload, pins, exampleRun, listLoop, conditionalLoop, schemas])
  const controls: Record<Step['kind'], () => ReactNode> = {
    trigger: () => <p>Starts a manual run or test. Existing schedules and webhooks can still use a workflow with this entry alone.</p>,
    schedule: () => triggerSettings,
    webhook: () => triggerSettings,
    plugin_trigger: () => <BlockInspector step={step} />,
    plugin_action: () => <BlockInspector step={step} />,
    plugin_condition: () => <BlockInspector step={step} />,
    script: () => <ScriptEditor config={config} change={change} importScript={importScript} save={save} busy={busy}
      sourceRevision={sourceRevision} />,
    if: () => <Condition predicate={config} change={predicate => change({ ...config, ...predicate })} options={options} />,
    switch: () => <Cases cases={config.cases ?? []} change={cases => change({ ...config, cases })} options={options} />,
    agent: () => <AgentSettings config={config} change={change} connection={connection} owner={profile}
      busy={busy} save={save} sourceRevision={sourceRevision} />,
    loop: () => <LoopSettings step={step} change={change} options={options} />,
    approval: () => <label>Approval question<Textarea rows={5} value={config.message ?? ''}
      onChange={event => change({ ...config, message: event.target.value })} /></label>,
    wait: () => <label>Seconds<Input type="number" min={1} max={604800} value={config.seconds ?? 60}
      onChange={event => change({ ...config, seconds: Number(event.target.value) })} /></label>
  }
  return <section className="workflows-inspector" aria-label="Step settings">
    <label>Step name<Input value={config.title ?? ''} onChange={event => change({ ...config, title: event.target.value })} /></label>
    {controls[step.kind]()}
    {remove && <Button type="button" tone="danger" className="workflows-remove-step" onClick={remove}>Remove step</Button>}
  </section>
}
