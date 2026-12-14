import { useI18n } from '@/i18n'
import type { SubagentExecution } from '@/lib/subagent-execution'
import { cn } from '@/lib/utils'

interface SubagentMachineProps {
  task: SubagentExecution
  className?: string
}

export function SubagentMachine({ task: { machine, remote }, className }: SubagentMachineProps) {
  const { t } = useI18n()
  const { execution } = t.agents
  const location = remote === undefined ? null : remote ? execution.remote : execution.local

  if (!machine && !location) {
    return null
  }

  return (
    <span
      className={cn('block min-w-0 wrap-anywhere whitespace-normal text-xs text-(--ui-text-secondary)', className)}
      data-slot="subagent-machine"
    >
      {location}
      {location && machine && ' · '}
      {machine && <bdi className="font-mono">{machine}</bdi>}
    </span>
  )
}
