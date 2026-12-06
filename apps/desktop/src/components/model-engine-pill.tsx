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
