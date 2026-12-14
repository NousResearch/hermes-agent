export interface SubagentExecution {
  machine?: string
  remote?: boolean
}

export function subagentExecution(
  source: { machine?: unknown; remote?: unknown },
  previous?: SubagentExecution
): SubagentExecution {
  const machine = typeof source.machine === 'string' ? source.machine.trim() : ''
  const remote = typeof source.remote === 'boolean' ? source.remote : undefined

  return {
    machine: machine || previous?.machine,
    remote: remote ?? previous?.remote
  }
}
