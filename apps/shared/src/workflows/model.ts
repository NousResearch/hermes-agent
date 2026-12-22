export type TriggerKind = 'trigger' | 'schedule' | 'webhook' | 'plugin_trigger'
export type StepKind =
  | TriggerKind
  | 'plugin_action'
  | 'plugin_condition'
  | 'script'
  | 'if'
  | 'switch'
  | 'agent'
  | 'channel'
  | 'approval'
  | 'wait'
  | 'loop'
export type Operator = 'eq' | 'ne' | 'gt' | 'gte' | 'lt' | 'lte' | 'exists' | 'missing'
export type ScriptLanguage = 'python' | 'javascript'
export type LoopMode = 'list' | 'count' | 'while'

/** Code stored in the definition and frozen into each run's snapshot. */
export interface ScriptSource {
  language: ScriptLanguage
  source: string
}

export const SCRIPT_STARTERS: Record<ScriptLanguage, string> = {
  python: 'import json\nimport sys\n\ndata = json.load(sys.stdin)\nprint(json.dumps(data["payload"]))\n',
  javascript:
    "const { readFileSync } = require('node:fs')\n\nconst data = JSON.parse(readFileSync(0, 'utf8'))\nconsole.log(JSON.stringify(data.payload))\n"
}

/** A condition that reads a path from the run payload or an upstream step's output. */
export interface Predicate {
  path: string
  op: Operator
  value?: unknown
}

/** A named output selected when this case is the first match. */
export interface SwitchCase extends Predicate {
  id: string
}

export type ChannelInput = string | { path: string }

export type StepConfig = Partial<Predicate & ScriptSource> & {
  block?: string
  version?: number
  title?: string
  file?: string
  profile?: string
  model?: string
  provider?: string
  prompt?: string
  platform?: string
  recipient?: ChannelInput
  subject?: ChannelInput
  body?: ChannelInput
  message?: string
  seconds?: number
  cases?: SwitchCase[]
  schedule?: string
  route?: string
  max_items?: number
  mode?: LoopMode
  max_attempts?: number
  condition?: Predicate
}

export interface Position {
  x: number
  y: number
}
export interface Step {
  id: string
  kind: StepKind
  config: StepConfig
  position?: Position
}
/** One directed edge activated by the source step's matching output handle. */
export interface Edge {
  source: string
  target: string
  sourceHandle: string
}
/** The versioned definition shared by the editor and the gateway validator. */
export interface Workflow {
  id: string
  name: string
  scenario: { version: 1; steps: Step[]; edges: Edge[] }
}
/** A history row with an epoch timestamp in seconds. */
export interface RunSummary {
  id: string
  status: string
  created: number
}
/** A substitute for a step's output during an editor test. */
export interface TestPin {
  port: string
  output: unknown
}
export type TestPins = Record<string, TestPin>
/** One step's checkpoint. Parents are the IDs that supplied its live inputs. */
export interface RunNode {
  status: string
  loop?: string
  iteration?: number
  iteration_path?: number[]
  last_item?: LoopIteration['input']
  execution_outcome?: 'completed_before_settlement'
  parents?: string[]
  profile?: string
  output?: unknown
  port?: string
  error?: string
  session_id?: string
  awaiting?: boolean
  pinned?: boolean
  started?: number
  finished?: number
}
/** An archived iteration keeps the virtual item output and its body checkpoints. */
export interface LoopIteration {
  input: { item: unknown; index: number; count: number; previous?: { index: number; outputs: Record<string, unknown> } }
  nodes: Record<string, RunNode>
  loops?: LoopHistories
}
type LoopHistories = Record<string, { iterations: LoopIteration[] }>

/** A persisted run with the definition as it existed at admission. */
export interface Run extends RunSummary {
  definition: Workflow
  source: string
  trigger?: string
  payload: unknown
  control?: string | null
  nodes: Record<string, RunNode>
  loops?: LoopHistories
  test?: { through: string | null; pins: TestPins }
}

/** Reconstruct a node's input from the saved payload and the live parents in its checkpoint. */
export function stepInput(run: Run, id: string) {
  const row = run.nodes[id]
  const parents = row?.parents
  if (!parents) {
    return undefined
  }
  const outputs = new Map<string, unknown>()
  const pending = parents.map(key => ({ key, item: key === row.loop ? row.iteration : undefined }))
  while (pending.length) {
    const { key: parent, item } = pending.pop()!
    if (outputs.has(parent)) {
      continue
    }
    const checkpoint = run.nodes[parent]
    const iteration =
      item === undefined ? undefined : (checkpoint?.last_item ?? run.loops?.[parent]?.iterations[item]?.input)
    outputs.set(parent, iteration ?? checkpoint?.output ?? null)
    pending.push(
      ...(checkpoint?.parents ?? []).map(key => ({
        key,
        item: key === checkpoint?.loop ? checkpoint.iteration : undefined
      }))
    )
  }
  return {
    payload: run.payload,
    inputs: Object.fromEntries(parents.map(key => [key, outputs.get(key)])),
    outputs: Object.fromEntries(outputs)
  }
}

/** Describe a persisted step outcome in the editor and run history. */
export function stepOutcome(node?: RunNode): string {
  if (node?.awaiting) {
    return 'Waiting for a response in chat'
  }
  if (node?.pinned) {
    return 'Pinned output'
  }
  if (node?.status === 'done' && node.port === 'exhausted' && node.last_item) {
    return 'Attempts exhausted'
  }
  switch (node?.status) {
    case 'done':
      return 'Succeeded'
    case 'excluded':
      return 'Outside test scope'
    case 'skipped':
      return 'Branch not taken'
    case 'approval':
      return 'Awaiting approval'
    case 'delay':
      return 'Waiting'
    case 'running':
      return 'Running'
    case 'looping':
      return 'Iterating'
    case 'failed':
      return 'Failed'
    case 'cancelled':
      return node.execution_outcome === 'completed_before_settlement' ? 'Cancelled · execution completed' : 'Cancelled'
    case 'interrupted':
      return 'Interrupted'
    default:
      return 'Pending'
  }
}

export const KIND_LABEL: Record<StepKind, string> = {
  plugin_trigger: 'Plugin trigger',
  plugin_action: 'Plugin action',
  plugin_condition: 'Plugin condition',
  trigger: 'Trigger',
  schedule: 'Schedule trigger',
  webhook: 'Webhook trigger',
  script: 'Script',
  if: 'If',
  switch: 'Switch',
  agent: 'Agent',
  channel: 'Channel',
  approval: 'Approval',
  wait: 'Wait',
  loop: 'Loop'
}

const PREDICATE: Predicate = { path: 'payload.type', op: 'eq', value: 'example' }

const CONFIG: Record<StepKind, (profile: string) => StepConfig> = {
  plugin_trigger: () => ({}),
  plugin_action: () => ({}),
  plugin_condition: () => ({}),
  trigger: () => ({}),
  schedule: () => ({ schedule: '0 9 * * *' }),
  webhook: () => ({ route: 'intake' }),
  script: () => ({ language: 'python', source: SCRIPT_STARTERS.python }),
  if: () => ({ ...PREDICATE }),
  switch: () => ({ cases: [{ ...PREDICATE, id: 'case-1' }] }),
  channel: () => ({}),
  agent: profile => ({ profile, prompt: '' }),
  approval: () => ({ message: '' }),
  wait: () => ({ seconds: 60 }),
  loop: () => ({ path: 'payload.items', max_items: 100 })
}

/** Entry nodes have an output and cannot receive a connection. */
export function isTrigger(kind: StepKind): kind is TriggerKind {
  return kind === 'trigger' || kind === 'schedule' || kind === 'webhook' || kind === 'plugin_trigger'
}

/** Use the requested entry if it still exists, then fall back to manual. */
export function testEntry(triggers: Step[], requested: string): string {
  return triggers.find(step => step.id === requested)?.id ?? triggers.find(step => step.kind === 'trigger')?.id ?? ''
}

/** Create a draft node whose ID stays stable as its display name and position change. */
export function addStep(kind: StepKind, profile: string, index: number): Step {
  return {
    id: kind === 'trigger' ? 'trigger' : `${kind}-${crypto.randomUUID().slice(0, 8)}`,
    kind,
    config: CONFIG[kind](profile),
    position: position(index)
  }
}

/** Seed an editable definition with the single trigger required by the runner. */
export function newWorkflow(): Workflow {
  return {
    id: `workflow-${crypto.randomUUID().slice(0, 8)}`,
    name: 'New workflow',
    scenario: { version: 1, steps: [addStep('trigger', '', 0)], edges: [] }
  }
}

/** Place nodes with no stored position in columns of four. */
export function position(index: number): Position {
  return { x: 36 + Math.floor(index / 4) * 245, y: 42 + (index % 4) * 120 }
}

/** Return the output names a node can select at runtime. */
export function ports(step: Step): string[] {
  switch (step.kind) {
    case 'plugin_condition':
    case 'if':
      return ['true', 'false']
    case 'switch':
      return [...(step.config.cases ?? []).map(item => item.id), 'default']
    case 'approval':
      return ['approved', 'rejected']
    case 'loop':
      return step.config.mode === 'while' || (step.config.mode === 'count' && step.config.condition)
        ? ['item', 'success', 'exhausted']
        : ['item', 'done']
    default:
      return ['out']
  }
}

/** Keep editor fixtures only for nodes and handles available in the current draft. */
export function compatibleTestPins(steps: Step[], pins: TestPins): TestPins {
  const active = new Map<string, TestPin>()
  for (const step of steps) {
    if (isTrigger(step.kind) || step.kind === 'loop' || !Object.hasOwn(pins, step.id)) {
      continue
    }
    const pin = pins[step.id]
    if (ports(step).includes(pin.port)) {
      active.set(step.id, pin)
    }
  }
  return Object.fromEntries(active)
}

/** Show the operator's title with a fallback to the step kind. */
export const stepTitle = (step: Step): string => step.config.title || stepKindLabel(step)

/** Display the selected loop mode wherever the editor names a node kind. */
export function stepKindLabel(step: Step): string {
  if (step.kind !== 'loop') {
    return KIND_LABEL[step.kind]
  }
  if (step.config.mode === 'count') {
    return step.config.condition ? 'Retry loop' : 'Count loop'
  }
  return step.config.mode === 'while' ? 'While loop' : 'Loop over items'
}
/** Identify an edge by both endpoints and the source handle, since branches can share a destination. */
export const edgeKey = (edge: Edge): string => JSON.stringify([edge.source, edge.target, edge.sourceHandle])

/** Accept a new edge only if it is distinct and leaves the draft acyclic. */
export function canConnect(edges: Edge[], proposed: Edge): boolean {
  if (edges.some(edge => edgeKey(edge) === edgeKey(proposed))) {
    return false
  }
  const visited = new Set<string>()
  const queue = [proposed.target]
  for (const id of queue) {
    if (id === proposed.source) {
      return false
    }
    if (visited.has(id)) {
      continue
    }
    visited.add(id)
    for (const edge of edges) {
      if (edge.source === id) {
        queue.push(edge.target)
      }
    }
  }
  return true
}
