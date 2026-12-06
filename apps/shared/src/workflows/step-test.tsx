import { useState } from 'react'

import { useWorkflowHost } from './host'

import { isTrigger, ports, type Run, type RunNode, type Step, stepInput, stepOutcome, type TestPin } from './model'

interface StepTestProps {
  step: Step
  run?: Run
  pin?: TestPin
  error?: string
  disabled: boolean
  test: () => void
  changePin: (pin?: TestPin) => void
}

/** Run through the selected step, inspect its execution, and override its test output. */
export function StepTest({ step, run, pin, error: submitError, disabled, test, changePin }: StepTestProps) {
  const { Button, Select, Textarea } = useWorkflowHost()
  const [editor, setEditor] = useState<{ port: string; text: string }>()
  const [error, setError] = useState('')
  const node = run && Object.hasOwn(run.nodes, step.id) ? run.nodes[step.id] : undefined
  const handles = ports(step)
  const canPin = !isTrigger(step.kind) && step.kind !== 'loop'

  /** Edit a pinned value, seed one from the latest result, or start with an empty object. */
  function edit() {
    const previous = pin ?? node
    setEditor({
      port: previous?.port && handles.includes(previous.port) ? previous.port : handles[0],
      text: JSON.stringify(previous?.output === undefined ? {} : previous.output, null, 2)
    })
    setError('')
  }

  /** Apply only valid fixture JSON and keep the draft available if parsing fails. */
  function apply() {
    if (!editor) return
    try {
      changePin({ port: editor.port, output: JSON.parse(editor.text) })
    } catch {
      setError('Pinned output must be valid JSON.')
      return
    }
    setEditor(undefined)
    setError('')
  }

  return <section className="workflows-panel workflows-step-test" aria-label="Step testing">
    <div className="workflows-actions workflows-section-heading">
      <div className="workflows-actions">
        {node && <small role="status">{stepOutcome(node)}</small>}
        {pin && !node?.pinned && <small>Output pinned for tests</small>}
      </div>
      <div className="workflows-actions">
        {canPin && !editor && <Button type="button" disabled={disabled} onClick={edit}>
          {pin ? 'Edit pinned output' : 'Mock output'}
        </Button>}
        <Button tone="primary" type="button" disabled={disabled || Boolean(editor)}
          onClick={test}>Test through step</Button>
      </div>
    </div>
    {submitError && <p role="alert">{submitError}</p>}
    {editor && <form className="workflows-pin-editor" onSubmit={event => { event.preventDefault(); apply() }}>
      {handles.length > 1 && <div className="workflows-field"><span>Output handle</span>
        <Select label="Output handle" value={editor.port} change={port => setEditor({ ...editor, port })}
          options={handles.map(value => ({ value, label: value }))} />
      </div>}
      <label>Pinned output (JSON)
        <Textarea rows={4} value={editor.text} spellCheck={false}
          onChange={event => setEditor({ ...editor, text: event.target.value })} />
      </label>
      {error && <p role="alert">{error}</p>}
      <div className="workflows-actions">
        <Button tone="primary" type="submit">Pin output</Button>
        <Button type="button" onClick={() => setEditor(undefined)}>Cancel editing</Button>
        {pin && <Button type="button" onClick={() => { changePin(); setEditor(undefined) }}>Remove pin</Button>}
      </div>
    </form>}
    {node && run && <StepData run={run} id={step.id} node={node} />}
  </section>
}

/** Render the recorded data envelope and outcome of a single step in a selected run. */
function StepData({ run, id, node }: { run: Run; id: string; node: RunNode }) {
  const input = stepInput(run, id)
  return <>
    {node.error && <p className="workflows-step-error" role="alert">{node.error}</p>}
    <div className="workflows-step-data">
      <details open>
        <summary>Output {node.port && <small>· {node.port}</small>}</summary>
        {node.output !== undefined ? <pre>{JSON.stringify(node.output, null, 2)}</pre> : <small>No output recorded</small>}
      </details>
      <details>
        <summary>Input</summary>
        {input ? <pre>{JSON.stringify(input, null, 2)}</pre> : <small>No input recorded</small>}
      </details>
    </div>
  </>
}
