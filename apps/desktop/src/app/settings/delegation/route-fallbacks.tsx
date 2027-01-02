import { FieldHint } from '@/components/ui/field'
import type { DelegationModelRoute, ProfileScope } from '@/hermes'

import { FallbackModelsField } from '../fallback-models-field'
import { countConfiguredFallbacks } from '../model-settings-unified'
import { useSettingsPagesCopy } from '../settings-pages-copy'

import { type ModelRouteDraft, routeFallbackList } from './routes'

interface RouteFallbacksProps {
  /** The edited chain if there is one, else the stored one. */
  value: DelegationModelRoute['fallback_providers']
  scope: ProfileScope
  error: null | string
  onChange: (patch: Pick<ModelRouteDraft, 'fallbacks' | 'fallbacksIncomplete'>) => void
}

/** Dialog form field for one route's fallback chain. */
export function RouteFallbacks({ value, scope, error, onChange }: RouteFallbacksProps) {
  const copy = useSettingsPagesCopy().model
  const normalized = routeFallbackList(value)
  const configured = countConfiguredFallbacks(normalized)

  return (
    // Zero-minimum column: a long model name truncates in its select instead of widening the dialog.
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-1.5" data-slot="route-fallbacks">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="text-xs font-medium text-foreground">{copy.fallbacks}</h3>
        <span className="text-xs text-muted-foreground">{configured > 0 ? `${configured} configured` : 'None'}</span>
      </div>
      <FieldHint>{copy.fallbacksDesc}</FieldHint>
      <FallbackModelsField
        onChange={fallbacks => onChange({ fallbacks })}
        onIncompleteChange={fallbacksIncomplete => onChange({ fallbacksIncomplete })}
        scope={scope}
        value={normalized}
        variant="dialog"
      />
      {error && <FieldHint error>{error}</FieldHint>}
    </div>
  )
}
