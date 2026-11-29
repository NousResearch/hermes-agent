import { type ReactNode, useEffect, useId, useMemo, useState } from 'react'

import { ComboboxInput } from '@/app/settings/combobox-input'

import { conditionPaths } from './condition-paths'
import { type Edge, type Operator, type Predicate, type Run, type Step, type StepConfig, type SwitchCase, type TestPins } from './model'
import { ScriptEditor } from './script-editor'

interface InspectorProps {
  step: Step
  edges: Edge[]
  exampleRun?: Run
  testPayload: string
  pins: TestPins
  change: (config: StepConfig) => void
  remove: () => void
  importScript: () => void
  save: () => void
  busy: boolean
}

type PathOptions = { paths: string[]; types: Map<string, string> }

/** Offer example paths while leaving expressions editable as plain text. */
function DataPath({ value, change, options }: { value: string; change: (next: string) => void; options: PathOptions }) {
  const field = useId()
  return <div className="workflows-path-field">
    <label htmlFor={field}>Data path</label>
    <ComboboxInput id={field} value={value} placeholder="inputs.step-id.field" onChange={change} browseOnFocus
      options={options.paths} renderOption={path => <span className="flex min-w-0 items-center gap-2">
        <code className="truncate" title={path}>{path}</code>
        <span className="shrink-0 text-(--ui-text-tertiary)">{options.types.get(path)}</span>
      </span>} />
  </div>
}

/** Keep intermediate typing in the field and pass parsed JSON values to the draft. */
function JsonValue({ value, change }: { value: unknown; change: (value: unknown) => void }) {
  const text = JSON.stringify(value ?? null)
  const [draft, setDraft] = useState(text)
  const [valid, setValid] = useState(true)
  useEffect(() => { setDraft(text); setValid(true) }, [text])
  return <label>JSON value
    <input value={draft} aria-invalid={!valid} onChange={event => {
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
  return <>
    <DataPath value={predicate.path ?? ''} change={path => change({ ...predicate, path })} options={options} />
    <label>Operator<select value={predicate.op} onChange={event => change({ ...predicate, op: event.target.value as Operator })}>
      <option value="eq">Equals</option><option value="ne">Does not equal</option>
      <option value="exists">Exists</option><option value="missing">Is missing</option>
    </select></label>
    {(predicate.op === 'eq' || predicate.op === 'ne') &&
      <JsonValue value={predicate.value} change={value => change({ ...predicate, value })} />}
  </>
}

/** Edit Switch cases in the same order the gateway will evaluate them. */
function Cases({ cases, change, options }: { cases: SwitchCase[]; change: (value: SwitchCase[]) => void; options: PathOptions }) {
  const update = (index: number, value: SwitchCase) => change(cases.map((item, i) => i === index ? value : item))
  return <>
    {cases.map((rule, index) => <fieldset key={index}>
      <legend>Case {index + 1}</legend>
      <label>Output name<input value={rule.id} onChange={event => update(index, { ...rule, id: event.target.value })} /></label>
      <Condition predicate={rule} change={value => update(index, { ...rule, ...value })} options={options} />
      {cases.length > 1 && <button type="button" onClick={() => change(cases.filter((_, i) => i !== index))}>Remove case</button>}
    </fieldset>)}
    <button type="button" disabled={cases.length >= 20} onClick={() => change([
      ...cases, { id: `case-${crypto.randomUUID().slice(0, 8)}`, path: 'payload.type', op: 'eq', value: '' }
    ])}>Add case</button>
  </>
}

/** Select the configuration controls for the current step kind. */
export function Inspector({ step, edges, exampleRun, testPayload, pins, change, remove, importScript, save, busy }: InspectorProps) {
  const config = step.config
  const options = useMemo(() => {
    const types = step.kind === 'if' || step.kind === 'switch'
      ? conditionPaths(edges, step.id, testPayload, pins, exampleRun) : new Map<string, string>()
    return { types, paths: [...types.keys()] }
  }, [step.kind, step.id, edges, testPayload, pins, exampleRun])
  const text = (field: 'profile' | 'prompt' | 'message', label: string, multiline = false) => {
    const props = { value: config[field] ?? '', onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
      change({ ...config, [field]: event.target.value }) }
    return <label>{label}{multiline ? <textarea {...props} rows={5} /> : <input {...props} />}</label>
  }
  const controls: Record<Step['kind'], () => ReactNode> = {
    trigger: () => <p>Receives the run payload from a manual, signed webhook, or scheduled trigger.</p>,
    script: () => <ScriptEditor config={config} change={change} importScript={importScript} save={save} busy={busy} />,
    if: () => <Condition predicate={config} change={predicate => change({ ...config, ...predicate })} options={options} />,
    switch: () => <Cases cases={config.cases ?? []} change={cases => change({ ...config, cases })} options={options} />,
    agent: () => <>{text('profile', 'Hermes profile')}{text('prompt', 'Prompt', true)}</>,
    approval: () => text('message', 'Approval question', true),
    wait: () => <label>Seconds<input type="number" min={1} max={604800} value={config.seconds ?? 60}
      onChange={event => change({ ...config, seconds: Number(event.target.value) })} /></label>
  }
  return <section className="workflows-inspector" aria-label="Step settings">
    <label>Step name<input value={config.title ?? ''} onChange={event => change({ ...config, title: event.target.value })} /></label>
    {controls[step.kind]()}
    {step.kind !== 'trigger' && <button type="button" onClick={remove}>Remove step</button>}
  </section>
}
