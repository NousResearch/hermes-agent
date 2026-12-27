import { FieldHint } from '@/components/ui/field'
import type { ProfileScope } from '@/hermes'
import { usePortalShell } from '@/store/shell-variant'

import { countConfiguredFallbacks, FallbackModelsSection } from '../model-settings-unified'
import { useSettingsPagesCopy } from '../settings-pages-copy'

import type { ModelRouteDraft } from './routes'

interface RouteFallbacksProps {
  /** The edited chain if there is one, else the stored one. */
  value: unknown
  scope: ProfileScope
  error: null | string
  onChange: (patch: Pick<ModelRouteDraft, 'fallbacks' | 'fallbacksIncomplete'>) => void
}

/** Settings › Models' "Fallback models" section, for one route. */
export function RouteFallbacks({ value, scope, error, onChange }: RouteFallbacksProps) {
  const copy = useSettingsPagesCopy().model
  const redesign = usePortalShell()
  const configured = countConfiguredFallbacks(value)

  const section = (
    <FallbackModelsSection
      bleed={false}
      description={copy.fallbacksDesc}
      id={null}
      onChange={fallbacks => onChange({ fallbacks })}
      onIncompleteChange={fallbacksIncomplete => onChange({ fallbacksIncomplete })}
      scope={scope}
      title={copy.fallbacks}
      value={value}
    />
  )

  return (
    // Zero-minimum column: a long model name truncates in its select instead of widening the dialog.
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-1.5" data-slot="route-fallbacks">
      {redesign ? (
        section
      ) : (
        // Classic's SettingsGroup and SettingsCard render neither a heading nor a card.
        <>
          <div className="flex items-baseline justify-between gap-3">
            <h3 className="font-medium">{copy.fallbacks}</h3>
            <span className="text-xs text-muted-foreground">
              {configured > 0 ? `${configured} configured` : 'None'}
            </span>
          </div>
          <p className="text-xs text-muted-foreground">{copy.fallbacksDesc}</p>
          <div className="fallback-models-card rounded-md border border-(--ui-stroke-tertiary) px-3 py-1">
            {section}
          </div>
        </>
      )}
      {error && <FieldHint error>{error}</FieldHint>}
    </div>
  )
}
