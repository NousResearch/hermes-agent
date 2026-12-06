import type { ReactElement } from 'react'

import { Button } from '@/components/ui/button'
import { Cpu, Loader2, StopFilled, Zap } from '@/lib/icons'
import { cn } from '@/lib/utils'
import type { LocalEngineView, LocalRuntimeJob } from '@/types/hermes'

import {
  engineJobRunning,
  type LocalModelsActionScope,
  setEngineServer,
  useBusyAction,
  useLocalModelsActionScope
} from './local-models-actions'
import { LocalModelsSectionFrame } from './local-models-section'
import { ListRow, Pill } from './primitives'

/** llama.cpp is the built-in engine; its install/update and server controls live in the runtime section. */
export const LLAMACPP_ENGINE = 'llamacpp'

type EnginePillKind = 'notInstalled' | 'running' | 'stopped'

function enginePillKind(engine: LocalEngineView): EnginePillKind {
  if (!engine.availability || !engine.availability.installed) {
    return 'notInstalled'
  }

  return engine.status?.server_running ? 'running' : 'stopped'
}

interface EngineRowProps {
  engine: LocalEngineView
  jobs: readonly LocalRuntimeJob[]
}

function EngineServerButton({ engine, jobs }: EngineRowProps): ReactElement {
  const scope: LocalModelsActionScope = useLocalModelsActionScope()
  const [busy, guarded] = useBusyAction()
  const running: boolean = Boolean(engine.status?.server_running)
  const disabled: boolean = busy || engineJobRunning(jobs, engine.name)
  const action: 'start' | 'stop' = running ? 'stop' : 'start'

  return (
    <Button
      className={cn(disabled && '[&_svg]:animate-spin')}
      disabled={disabled}
      onClick={() => void guarded(() => setEngineServer(scope, engine.name, action))}
      size="sm"
      variant="outline"
    >
      {disabled ? <Loader2 /> : running ? <StopFilled /> : <Zap />}
      {running ? scope.copy.stop : scope.copy.start}
    </Button>
  )
}

function EngineRow({ engine, jobs }: EngineRowProps): ReactElement {
  const { copy } = useLocalModelsActionScope()
  const kind: EnginePillKind = enginePillKind(engine)
  const availability = engine.availability
  const manageable: boolean = engine.name !== LLAMACPP_ENGINE && kind !== 'notInstalled'

  const pillText: string =
    kind === 'running' ? copy.engineRunning : kind === 'stopped' ? copy.engineStopped : copy.engineNotInstalled

  const notes: string[] = []

  if (availability?.installed && availability.version) {
    notes.push(copy.engineVersion(availability.version))
  }

  if (kind === 'notInstalled' && availability?.reason) {
    notes.push(availability.reason)
  }

  return (
    <ListRow
      action={manageable ? <EngineServerButton engine={engine} jobs={jobs} /> : undefined}
      description={
        <>
          {notes.length > 0 && <span className="block">{notes.join(' · ')}</span>}

          {engine.error && <span className="block text-destructive">{engine.error}</span>}
        </>
      }
      title={
        <span className="inline-flex items-center gap-2">
          {engine.display_name}

          <Pill tone={kind === 'running' ? 'success' : 'muted'}>{pillText}</Pill>
        </span>
      }
    />
  )
}

export interface LocalModelsEnginesSectionProps {
  engines: readonly LocalEngineView[]
  jobs: readonly LocalRuntimeJob[]
}

export function LocalModelsEnginesSection({ engines, jobs }: LocalModelsEnginesSectionProps): ReactElement | null {
  const { copy } = useLocalModelsActionScope()

  if (engines.length === 0) {
    return null
  }

  return (
    <LocalModelsSectionFrame icon={Cpu} meta={`${engines.length}`} title={copy.engines}>
      {engines.map(engine => (
        <EngineRow engine={engine} jobs={jobs} key={engine.name} />
      ))}
    </LocalModelsSectionFrame>
  )
}
