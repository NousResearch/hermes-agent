import type { ModelOptionProvider } from '@hermes/shared'
import type { ReactElement } from 'react'

import { Pill } from '@/app/settings/primitives'
import { cn } from '@/lib/utils'

/** The display name of the plugin engine serving `model` in this provider row,
 *  or null for everything else: the server only lists plugin-engine models in
 *  `model_engines`, so bare llama.cpp ids and other providers carry no pill. */
export function modelEngineLabel(provider: ModelOptionProvider, model: string): null | string {
  return provider.model_engines?.[model]?.engine_label ?? null
}

/** The id to show for `model` in a row that carries an engine pill: the engine's own
 *  (unqualified) id, since the pill already names the engine (`strata:qwen3` → `qwen3`).
 *  Every other model id is returned unchanged. Selection and search keep the qualified id. */
export function modelEngineDisplayId(provider: ModelOptionProvider, model: string): string {
  const engine = provider.model_engines?.[model]?.engine
  const prefix = engine ? `${engine}:` : ''

  return prefix && model.startsWith(prefix) ? model.slice(prefix.length) : model
}

/** The engine tag shown beside a Local model — the same primary Pill the Local
 *  Models page puts on its engine rows, so the tag reads identically on both
 *  surfaces. `onPrimary` keeps it legible on a row filled with the primary colour. */
export function ModelEnginePill({ label, onPrimary = false }: { label: string; onPrimary?: boolean }): ReactElement {
  return (
    <Pill
      className={cn('font-sans', onPrimary && 'bg-primary-foreground/15 text-primary-foreground')}
      data-model-engine-pill=""
      tone="primary"
    >
      {label}
    </Pill>
  )
}
