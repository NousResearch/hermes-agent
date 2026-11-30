import { type ReactNode, useEffect, useId, useMemo, useState } from 'react'

import { useWorkflowHost } from './host'

import { conditionPaths } from './condition-paths'
import { AgentSettings } from './agent-settings'
import { type Edge, type Operator, type Predicate, type Run, type Step, type StepConfig, type SwitchCase, type TestPins } from './model'
import { ScriptEditor } from './script-editor'

interface InspectorProps {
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

/** Edit the path, operator, and comparison value shared by If and Switch. */
function Condition({ predicate, change, options }: {
  predicate: Partial<Predicate>; change: (value: Partial<Predicate>) => void; options: PathOptions
}) {
  const { Select } = useWorkflowHost()
  return <>
    <DataPath value={predicate.path ?? ''} change={path => change({ ...predicate, path })} options={options} />
    <div className="workflows-field"><span>Operator</span>
      <Select label="Operator" value={predicate.op ?? 'eq'} change={value => change({ ...predicate, op: value as Operator })}
        options={[{ value: 'eq', label: 'Equals' }, { value: 'ne', label: 'Does not equal' },
          { value: 'exists', label: 'Exists' }, { value: 'missing', label: 'Is missing' }]} />
    </div>
    {(predicate.op === 'eq' || predicate.op === 'ne') &&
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

/** Select the configuration controls for the current step kind. */
export function Inspector({ step, triggerSettings, connection, profile, edges, exampleRun, testPayload, pins, change, remove, importScript,
  save, busy, sourceRevision }: InspectorProps) {
  const { Button, Input, Textarea } = useWorkflowHost()
  const config = step.config
  const options = useMemo(() => {
    const types = step.kind === 'if' || step.kind === 'switch' || step.kind === 'loop'
      ? conditionPaths(edges, step.id, testPayload, pins, exampleRun, step.kind === 'loop') : new Map<string, string>()
    return { types, paths: [...types.keys()] }
  }, [step.kind, step.id, edges, testPayload, pins, exampleRun])
  const controls: Record<Step['kind'], () => ReactNode> = {
    trigger: () => <p>Starts a manual run or test. Existing schedules and webhooks can still use a workflow with this entry alone.</p>,
    schedule: () => triggerSettings,
    webhook: () => triggerSettings,
    script: () => <ScriptEditor config={config} change={change} importScript={importScript} save={save} busy={busy}
      sourceRevision={sourceRevision} />,
    if: () => <Condition predicate={config} change={predicate => change({ ...config, ...predicate })} options={options} />,
    switch: () => <Cases cases={config.cases ?? []} change={cases => change({ ...config, cases })} options={options} />,
    agent: () => <AgentSettings config={config} change={change} connection={connection} owner={profile}
      busy={busy} save={save} sourceRevision={sourceRevision} />,
    loop: () => <>
      <DataPath label="Array path" value={config.path ?? ''} change={path => change({ ...config, path })} options={options} />
      <label>Maximum items<Input type="number" min={1} max={100} value={config.max_items ?? 100}
        onChange={event => change({ ...config, max_items: Number(event.target.value) })} /></label>
      <small>Connect Item to the steps that repeat. In those steps, read <code>outputs.{step.id}.item</code>.</small>
      <small>Connect Done to continue after all items. Its output contains the results in order.</small>
    </>,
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
