import { useState } from 'react'

import { canConnect, type Edge, edgeKey, isTrigger, ports, type Step, stepTitle, type Workflow } from './model'

interface ConnectionsProps {
  step: Step
  scenario: Workflow['scenario']
  change: (edges: Edge[]) => void
}

/** Edit the selected node's outgoing edges using its declared output handles. */
export function Connections({ step, scenario, change }: ConnectionsProps) {
  const [port, setPort] = useState('')
  const [target, setTarget] = useState('')
  const outputs = ports(step)
  const sourceHandle = outputs.includes(port) ? port : outputs[0]
  const possible = scenario.steps.filter(item => item.id !== step.id && !isTrigger(item.kind))
  const destination = possible.find(item => item.id === target)
  const edges = scenario.edges.filter(edge => edge.source === step.id)
  const candidate = { source: step.id, target, sourceHandle }
  return <section aria-label="Connections" className="workflows-panel workflows-connections">
    {edges.length === 0 && <p className="workflows-tray-empty">No outgoing connections.</p>}
    <div className="workflows-actions workflows-field-row workflows-wiring">
      <label>Output<select value={sourceHandle} onChange={event => setPort(event.target.value)}>
        {outputs.map(output => <option key={output}>{output}</option>)}
      </select></label>
      <label className="workflows-target">Target step<select value={destination?.id ?? ''} onChange={event => setTarget(event.target.value)}>
        <option value="">Select a step</option>
        {possible.map(item => <option key={item.id} value={item.id}>{stepTitle(item)} · {item.id}</option>)}
      </select></label>
      <button type="button" disabled={!destination || !canConnect(scenario.edges, candidate)}
        onClick={() => change([...scenario.edges, candidate])}>Connect</button>
    </div>
    {edges.length > 0 && <ul className="workflows-edges">
      {edges.map(edge => {
        const node = scenario.steps.find(item => item.id === edge.target)
        return <li key={edgeKey(edge)} className="workflows-actions workflows-connection">
          <span><code>{edge.sourceHandle}</code> <span aria-hidden="true">→</span> {node ? stepTitle(node) : edge.target}</span>
          <button type="button" onClick={() => change(scenario.edges.filter(item => edgeKey(item) !== edgeKey(edge)))}>
            Remove connection
          </button>
        </li>
      })}
    </ul>}
  </section>
}
