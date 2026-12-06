import type { ReactElement } from 'react'

import { Button } from '@/components/ui/button'
import { Cpu, Loader2, StopFilled, Zap } from '@/lib/icons'
import { cn } from '@/lib/utils'
import type { LocalRuntimeJob } from '@/types/hermes'
import type { LocalEngineView } from '@/types/local-engines'

import {
  engineJobRunning,
  type LocalModelsActionScope,
  setEngineServer,
  useBusyAction,
  useLocalModelsActionScope
} from './local-models-actions'
import { LocalModelsSectionFrame } from './local-models-section'
import { ListRow, ListRowSkeleton, Pill } from './primitives'

/** llama.cpp is the built-in engine; its install/update and server controls live in the runtime section. */
export const LLAMACPP_ENGINE = 'llamacpp'

/** An erroring engine shows its error row and no models, even if part of its payload arrived. */
export function visibleEngineModels(engine: LocalEngineView): LocalEngineView['models'] {
  return engine.error ? [] : engine.models
}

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
        notes.length > 0 || engine.error ? (
          <>
            {notes.length > 0 && <span className="block">{notes.join(' · ')}</span>}

            {engine.error && <span className="block text-destructive">{engine.error}</span>}
          </>
        ) : undefined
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
  /** undefined while the first engines read is in flight (or when it failed). */
  engines: readonly LocalEngineView[] | undefined
  jobs: readonly LocalRuntimeJob[]
  loading: boolean
}

export function LocalModelsEnginesSection({
  engines,
  jobs,
  loading
}: LocalModelsEnginesSectionProps): ReactElement | null {
  const { copy } = useLocalModelsActionScope()

  if (loading) {
    return (
      <LocalModelsSectionFrame icon={Cpu} title={copy.engines}>
        <ListRowSkeleton />
      </LocalModelsSectionFrame>
    )
  }

  if (!engines || engines.length === 0) {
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
