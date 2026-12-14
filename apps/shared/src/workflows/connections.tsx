import { useState } from 'react'

import { useWorkflowHost } from './host'
import { canConnect, type Edge, edgeKey, isTrigger, ports, type Step, stepTitle, type Workflow } from './model'

interface ConnectionsProps {
  step: Step
  scenario: Workflow['scenario']
  change: (edges: Edge[]) => void
}

/** Edit the selected node's outgoing edges using its declared output handles. */
export function Connections({ step, scenario, change }: ConnectionsProps) {
  const { Button, Select } = useWorkflowHost()
  const [port, setPort] = useState('')
  const [target, setTarget] = useState('')
  const outputs = ports(step)
  const sourceHandle = outputs.includes(port) ? port : outputs[0]
  const possible = scenario.steps.filter(item => item.id !== step.id && !isTrigger(item.kind))
  const destination = possible.find(item => item.id === target)
  const edges = scenario.edges.filter(edge => edge.source === step.id)
  const candidate = { source: step.id, target, sourceHandle }
  return (
    <section aria-label="Connections" className="workflows-panel workflows-connections">
      {edges.length === 0 && <p className="workflows-tray-empty">No outgoing connections.</p>}
      <div className="workflows-actions workflows-field-row workflows-wiring">
        <div className="workflows-field">
          <span>Output</span>
          <Select
            change={setPort}
            label="Output"
            options={outputs.map(value => ({ value, label: value }))}
            value={sourceHandle}
          />
        </div>
        <div className="workflows-field workflows-target">
          <span>Target step</span>
          <Select
            change={setTarget}
            label="Target step"
            options={possible.map(item => ({ value: item.id, label: `${stepTitle(item)} · ${item.id}` }))}
            placeholder="Select a step"
            value={destination?.id ?? ''}
          />
        </div>
        <Button
          disabled={!destination || !canConnect(scenario.edges, candidate)}
          onClick={() => change([...scenario.edges, candidate])}
          type="button"
        >
          Connect
        </Button>
      </div>
      {edges.length > 0 && (
        <ul className="workflows-edges">
          {edges.map(edge => {
            const node = scenario.steps.find(item => item.id === edge.target)
            return (
              <li className="workflows-actions workflows-connection" key={edgeKey(edge)}>
                <span>
                  <code>{edge.sourceHandle}</code> <span aria-hidden="true">→</span>{' '}
                  {node ? stepTitle(node) : edge.target}
                </span>
                <Button
                  onClick={() => change(scenario.edges.filter(item => edgeKey(item) !== edgeKey(edge)))}
                  type="button"
                >
                  Remove connection
                </Button>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
