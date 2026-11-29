export type StepKind = 'trigger' | 'script' | 'if' | 'switch' | 'agent' | 'approval' | 'wait'
export type Operator = 'eq' | 'ne' | 'exists' | 'missing'

export interface Predicate {
  path: string
  op: Operator
  value?: unknown
}

export interface SwitchCase extends Predicate {
  id: string
}

export type StepConfig = Partial<Predicate> & {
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
export interface Edge { source: string; target: string; sourceHandle: string }
export interface Workflow {
  id: string
  name: string
  scenario: { version: 1; steps: Step[]; edges: Edge[] }
}
export interface RunSummary { id: string; status: string; created: number }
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
  script: () => ({ file: '' }),
  if: () => ({ ...PREDICATE }),
  switch: () => ({ cases: [{ ...PREDICATE, id: 'case-1' }] }),
  agent: profile => ({ profile, prompt: '' }),
  approval: () => ({ message: '' }),
  wait: () => ({ seconds: 60 })
}

export function addStep(kind: StepKind, profile: string, index: number): Step {
  return { id: kind === 'trigger' ? 'trigger' : `${kind}-${crypto.randomUUID().slice(0, 8)}`, kind,
    config: CONFIG[kind](profile), position: position(index) }
}

export function newWorkflow(): Workflow {
  return { id: `workflow-${crypto.randomUUID().slice(0, 8)}`, name: 'New workflow',
    scenario: { version: 1, steps: [addStep('trigger', '', 0)], edges: [] } }
}

export function position(index: number): Position {
  return { x: 36 + Math.floor(index / 4) * 245, y: 42 + (index % 4) * 120 }
}

export function ports(step: Step): string[] {
  switch (step.kind) {
    case 'if': return ['true', 'false']
    case 'switch': return [...(step.config.cases ?? []).map(item => item.id), 'default']
    case 'approval': return ['approved', 'rejected']
    default: return ['out']
  }
}

export const stepTitle = (step: Step): string => step.config.title || KIND_LABEL[step.kind]
export const edgeKey = (edge: Edge): string => JSON.stringify([edge.source, edge.target, edge.sourceHandle])
