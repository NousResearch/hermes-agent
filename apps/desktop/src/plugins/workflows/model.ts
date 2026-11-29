export type StepKind = 'trigger' | 'script' | 'if' | 'switch' | 'agent' | 'approval' | 'wait'
export type Operator = 'eq' | 'ne' | 'exists' | 'missing'
export type ScriptLanguage = 'python' | 'javascript'

/** Code stored in the definition and frozen into each run's snapshot. */
export interface ScriptSource {
  language: ScriptLanguage
  source: string
}

export const SCRIPT_STARTERS: Record<ScriptLanguage, string> = {
  python: 'import json\nimport sys\n\ndata = json.load(sys.stdin)\nprint(json.dumps(data["payload"]))\n',
  javascript: "const { readFileSync } = require('node:fs')\n\nconst data = JSON.parse(readFileSync(0, 'utf8'))\nconsole.log(JSON.stringify(data.payload))\n"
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

export type StepConfig = Partial<Predicate & ScriptSource> & {
  title?: string
  file?: string
  profile?: string
  prompt?: string
  message?: string
  seconds?: number
  cases?: SwitchCase[]
}

export interface Position { x: number; y: number }
export interface Step { id: string; kind: StepKind; config: StepConfig; position?: Position }
/** One directed edge activated by the source step's matching output handle. */
export interface Edge { source: string; target: string; sourceHandle: string }
/** The versioned definition shared by the editor and the gateway validator. */
export interface Workflow {
  id: string
  name: string
  scenario: { version: 1; steps: Step[]; edges: Edge[] }
}
/** A history row with an epoch timestamp in seconds. */
export interface RunSummary { id: string; status: string; created: number }
/** A persisted run with the definition as it existed at admission. */
export interface Run extends RunSummary {
  definition: Workflow
  source: string
  payload: unknown
  control?: string | null
  nodes: Record<string, { status: string; profile?: string; output?: unknown; error?: string; session_id?: string; awaiting?: boolean }>
}

export const KIND_LABEL: Record<StepKind, string> = {
  trigger: 'Trigger',
  script: 'Script',
  if: 'If',
  switch: 'Switch',
  agent: 'Agent',
  approval: 'Approval',
  wait: 'Wait'
}

const PREDICATE: Predicate = { path: 'payload.type', op: 'eq', value: 'example' }

const CONFIG: Record<StepKind, (profile: string) => StepConfig> = {
  trigger: () => ({}),
  script: () => ({ language: 'python', source: SCRIPT_STARTERS.python }),
  if: () => ({ ...PREDICATE }),
  switch: () => ({ cases: [{ ...PREDICATE, id: 'case-1' }] }),
  agent: profile => ({ profile, prompt: '' }),
  approval: () => ({ message: '' }),
  wait: () => ({ seconds: 60 })
}

/** Create a draft node whose ID stays stable as its display name and position change. */
export function addStep(kind: StepKind, profile: string, index: number): Step {
  return { id: kind === 'trigger' ? 'trigger' : `${kind}-${crypto.randomUUID().slice(0, 8)}`, kind,
    config: CONFIG[kind](profile), position: position(index) }
}

/** Seed an editable definition with the single trigger required by the runner. */
export function newWorkflow(): Workflow {
  return { id: `workflow-${crypto.randomUUID().slice(0, 8)}`, name: 'New workflow',
    scenario: { version: 1, steps: [addStep('trigger', '', 0)], edges: [] } }
}

/** Place nodes with no stored position in columns of four. */
export function position(index: number): Position {
  return { x: 36 + Math.floor(index / 4) * 245, y: 42 + (index % 4) * 120 }
}

/** Return the output names a node can select at runtime. */
export function ports(step: Step): string[] {
  switch (step.kind) {
    case 'if': return ['true', 'false']
    case 'switch': return [...(step.config.cases ?? []).map(item => item.id), 'default']
    case 'approval': return ['approved', 'rejected']
    default: return ['out']
  }
}

/** Show the operator's title with a fallback to the step kind. */
export const stepTitle = (step: Step): string => step.config.title || KIND_LABEL[step.kind]
/** Identify an edge by both endpoints and the source handle, since branches can share a destination. */
export const edgeKey = (edge: Edge): string => JSON.stringify([edge.source, edge.target, edge.sourceHandle])
