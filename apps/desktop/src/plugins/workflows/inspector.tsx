import { type ReactNode, useEffect, useState } from 'react'

import { type Operator, type Predicate, type Step, type StepConfig, type SwitchCase } from './model'
import { ScriptEditor } from './script-editor'

interface InspectorProps {
  step: Step
  change: (config: StepConfig) => void
  remove: () => void
  importScript: () => void
  save: () => void
  busy: boolean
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
function Condition({ predicate, change }: { predicate: Partial<Predicate>; change: (value: Partial<Predicate>) => void }) {
  return <>
    <label>Data path<input value={predicate.path ?? ''} placeholder="inputs.step-id.field"
      onChange={event => change({ ...predicate, path: event.target.value })} /></label>
    <label>Operator<select value={predicate.op} onChange={event => change({ ...predicate, op: event.target.value as Operator })}>
      <option value="eq">Equals</option><option value="ne">Does not equal</option>
      <option value="exists">Exists</option><option value="missing">Is missing</option>
    </select></label>
    {(predicate.op === 'eq' || predicate.op === 'ne') &&
      <JsonValue value={predicate.value} change={value => change({ ...predicate, value })} />}
  </>
}

/** Edit Switch cases in the same order the gateway will evaluate them. */
function Cases({ cases, change }: { cases: SwitchCase[]; change: (value: SwitchCase[]) => void }) {
  const update = (index: number, value: SwitchCase) => change(cases.map((item, i) => i === index ? value : item))
  return <>
    {cases.map((rule, index) => <fieldset key={index}>
      <legend>Case {index + 1}</legend>
      <label>Output name<input value={rule.id} onChange={event => update(index, { ...rule, id: event.target.value })} /></label>
      <Condition predicate={rule} change={value => update(index, { ...rule, ...value })} />
      {cases.length > 1 && <button type="button" onClick={() => change(cases.filter((_, i) => i !== index))}>Remove case</button>}
    </fieldset>)}
    <button type="button" disabled={cases.length >= 20} onClick={() => change([
      ...cases, { id: `case-${crypto.randomUUID().slice(0, 8)}`, path: 'payload.type', op: 'eq', value: '' }
    ])}>Add case</button>
  </>
}

/** Select the configuration controls for the current step kind. */
export function Inspector({ step, change, remove, importScript, save, busy }: InspectorProps) {
  const config = step.config
  const text = (field: 'profile' | 'prompt' | 'message', label: string, multiline = false) => {
    const props = { value: config[field] ?? '', onChange: (event: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
      change({ ...config, [field]: event.target.value }) }
    return <label>{label}{multiline ? <textarea {...props} rows={5} /> : <input {...props} />}</label>
  }
  const controls: Record<Step['kind'], () => ReactNode> = {
    trigger: () => <p>Receives the run payload from a manual, signed webhook, or scheduled trigger.</p>,
    script: () => <ScriptEditor config={config} change={change} importScript={importScript} save={save} busy={busy} />,
    if: () => <Condition predicate={config} change={predicate => change({ ...config, ...predicate })} />,
    switch: () => <Cases cases={config.cases ?? []} change={cases => change({ ...config, cases })} />,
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
