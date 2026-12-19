import type { ModelOptionProvider } from '@hermes/shared'
import { DEFAULT_REASONING_EFFORT, REASONING_EFFORT_VALUES } from '@hermes/shared'
import { type ReactNode, useMemo } from 'react'

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import { findCatalogProvider, persistentReasoningOffered } from '@/lib/model-options'
import { composerServiceTier } from '@/lib/model-status-label'
import { offeredEfforts } from '@/lib/reasoning-effort'
import { cn } from '@/lib/utils'
import type { HermesConfigRecord } from '@/types/hermes'

import { CONTROL_TEXT } from './constants'
import { getNested } from './helpers'
import { ListRow } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'
import type { ModelDefaultKey } from './use-main-model-apply'

interface MainModelDefaultsProps {
  config: HermesConfigRecord
  disabled?: boolean
  extraRows?: ReactNode
  mainModel: { model: string; provider: string }
  onChange: (key: ModelDefaultKey, value: boolean | string) => void
  staged?: Partial<Record<ModelDefaultKey, boolean | string>>
  providers: readonly ModelOptionProvider[]
  /** Tight popover use (Agents card): no "Defaults" heading, small top gap. */
  compact?: boolean
  unifiedLayout?: boolean
}

function reasoningValue(effort: unknown, persistentOffered: boolean) {
  // A hand-written boolean false is Off, not an empty select.
  const raw = String(effort ?? '')
    .trim()
    .toLowerCase()

  // A saved Persistent default the model does not offer reads as an empty select, not a stale pick.
  if (raw === 'persistent' && !persistentOffered) {
    return ''
  }

  return raw === 'false' || raw === 'disabled' ? 'none' : raw || DEFAULT_REASONING_EFFORT
}

export function MainModelDefaults({
  compact,
  config,
  disabled,
  extraRows,
  mainModel,
  onChange,
  providers,
  staged,
  unifiedLayout
}: MainModelDefaultsProps) {
  const { t } = useI18n()
  const m = t.settings.model

  // Capabilities of the model these defaults are shown for — gates the profile-default
  // reasoning/speed controls the same way the composer picker gates per-model
  // edits (reasoning defaults on, fast defaults off when unreported).
  const mainCaps = useMemo(() => {
    const row = findCatalogProvider(providers, mainModel.provider)

    return row?.capabilities?.[mainModel.model]
  }, [providers, mainModel])

  const mainPersistent = persistentReasoningOffered(
    findCatalogProvider(providers, mainModel.provider)?.capabilities,
    mainModel.model
  )

  const reasoningSupported = mainCaps?.reasoning ?? true
  const fastSupported = mainCaps?.fast ?? false
  const ultrafastSupported = mainCaps?.ultrafast ?? false

  const effortValue = reasoningValue(
    staged?.['agent.reasoning_effort'] ?? getNested(config, 'agent.reasoning_effort'),
    mainPersistent
  )

  // One profile-default speed: Standard, Fast (Priority) or Ultrafast. Ultrafast
  // only shows as a choice on models that offer it.
  const tier = composerServiceTier(staged?.['agent.service_tier'] ?? getNested(config, 'agent.service_tier'))
  const fastOn = tier === 'priority'
  const speedValue = fastOn ? 'fast' : tier === 'ultrafast' ? 'ultrafast' : 'normal'

  if (!reasoningSupported && !fastSupported && !ultrafastSupported && !extraRows) {
    return null
  }

  const rows = (
    <>
      {reasoningSupported && (
        <ListRow
          action={
            <Select
              disabled={disabled}
              onValueChange={value => void onChange('agent.reasoning_effort', value)}
              value={effortValue}
            >
              <SelectTrigger aria-label={m.reasoning} className={cn('min-w-28', CONTROL_TEXT)}>
                <SelectValue placeholder={t.shell.modelOptions.persistent} />
              </SelectTrigger>
              <SelectContent>
                {offeredEfforts(REASONING_EFFORT_VALUES, mainPersistent).map(value => (
                  <SelectItem key={value} value={value}>
                    {value === 'none' ? m.reasoningOff : t.shell.modelOptions[value]}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          }
          title={m.reasoning}
        />
      )}
      {ultrafastSupported ? (
        <ListRow
          action={
            <Select
              disabled={disabled}
              onValueChange={value => void onChange('agent.service_tier', value)}
              value={speedValue}
            >
              <SelectTrigger aria-label={m.speed} className={cn('min-w-28', CONTROL_TEXT)}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="normal">{m.speedStandard}</SelectItem>
                {fastSupported && <SelectItem value="fast">{t.shell.modelOptions.fast}</SelectItem>}
                <SelectItem value="ultrafast">{t.shell.modelOptions.ultrafast}</SelectItem>
              </SelectContent>
            </Select>
          }
          title={m.speed}
        />
      ) : (
        fastSupported && (
          <ListRow
            action={
              <Switch
                aria-label={t.shell.modelOptions.fast}
                checked={fastOn}
                disabled={disabled}
                onCheckedChange={checked => void onChange('agent.service_tier', checked ? 'fast' : 'normal')}
                size="xs"
              />
            }
            title={t.shell.modelOptions.fast}
          />
        )
      )}
      {extraRows}
    </>
  )

  if (unifiedLayout) {
    return (
      <SettingsGroup title={m.defaultsLabel}>
        <SettingsCard data-slot="unified-model-defaults-card">{rows}</SettingsCard>
      </SettingsGroup>
    )
  }

  return (
    <div className={cn('grid gap-1', compact ? 'mt-2' : 'mt-6')}>
      {!compact && <p className="mb-1 text-xs text-muted-foreground">{m.defaultsLabel}</p>}
      {rows}
    </div>
  )
}
