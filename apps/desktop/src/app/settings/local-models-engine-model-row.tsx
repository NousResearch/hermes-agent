import type { ReactElement } from 'react'

import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { Check, Download, Eject, Loader2, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import type { LocalRuntimeJob } from '@/types/hermes'
import type { LocalEngineModel, LocalEngineView } from '@/types/local-engines'

import {
  ejectEngineModelNow,
  engineJobRunning,
  type LocalModelsActionScope,
  removeEngineModelNow,
  runEngineModelJob,
  useBusyAction,
  useLocalModelsActionScope
} from './local-models-actions'
import { ListRow, Pill } from './primitives'

export interface EngineModelRowProps {
  /** This model is the profile's default for new chats. */
  active: boolean
  engine: LocalEngineView
  model: LocalEngineModel
  jobs: readonly LocalRuntimeJob[]
}

function StatePill({ state }: { state: LocalEngineModel['state'] }): ReactElement | null {
  const { copy } = useLocalModelsActionScope()

  switch (state) {
    case 'loaded':
      return <Pill>{copy.loadedPill}</Pill>
    case 'loading':
      return (
        <Pill>
          <Loader2 className="mr-1 size-3 animate-spin" />
          {copy.engineModelLoading}
        </Pill>
      )
    case 'not_running':
    case 'stopped':
      return <Pill>{copy.engineStopped}</Pill>
    default:
      return null
  }
}

export function EngineModelRow({ active, engine, model, jobs }: EngineModelRowProps): ReactElement {
  const scope: LocalModelsActionScope = useLocalModelsActionScope()
  const { copy } = scope
  const [busy, guarded] = useBusyAction()
  // Every action on a model shares its job target, so one running job parks the row's buttons.
  const disabled: boolean = busy || engineJobRunning(jobs, model.qualified_id)
  const canLoad: boolean = model.state === 'unloaded' || model.state === 'not_running'
  const canEject: boolean = model.state === 'loaded' || model.state === 'loading'

  async function handleRemove(): Promise<void> {
    if (window.confirm(copy.removeModelConfirm(model.display_name))) {
      await guarded(() => removeEngineModelNow(scope, engine.name, model))
    }
  }

  return (
    <ListRow
      action={
        <div className="flex items-center justify-end gap-2">
          <StatePill state={model.state} />

          {active ? (
            <Tip label={copy.activeDetail}>
              <Pill tone="primary">
                <Check className="mr-1 size-3" />
                {copy.activePill}
              </Pill>
            </Tip>
          ) : (
            <Button
              disabled={disabled}
              onClick={() => void guarded(() => runEngineModelJob(scope, 'activate', model, engine.name))}
              size="sm"
            >
              <Check />
              {copy.useAction}
            </Button>
          )}

          {canLoad && (
            <Button
              className={cn(disabled && '[&_svg]:animate-spin')}
              disabled={disabled}
              onClick={() => void guarded(() => runEngineModelJob(scope, 'load', model, engine.name))}
              size="sm"
              variant="outline"
            >
              {disabled ? <Loader2 /> : <Download />}
              {copy.load}
            </Button>
          )}

          {canEject && (
            <Tip label={copy.ejectTip}>
              <Button
                aria-label={copy.ejectTip}
                disabled={disabled}
                onClick={() => void guarded(() => ejectEngineModelNow(scope, engine.name, model))}
                size="icon"
                variant="ghost"
              >
                <Eject />
              </Button>
            </Tip>
          )}

          <Tip label={copy.removeModel}>
            <Button
              aria-label={copy.removeModel}
              disabled={disabled}
              onClick={() => void handleRemove()}
              size="icon"
              variant="ghost"
            >
              <Trash2 />
            </Button>
          </Tip>
        </div>
      }
      description={model.detail ?? undefined}
      title={
        <span className="inline-flex items-center gap-2">
          <span className="truncate font-mono text-[0.8rem]">{model.display_name}</span>

          <Pill tone="primary">{engine.display_name}</Pill>
        </span>
      }
    />
  )
}
