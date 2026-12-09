/**
 * The bot's reasoning level, next to its model in the profile editor.
 *
 * Writes the profile's `agent.reasoning_effort` (the level every session of
 * the bot starts at), on the same scale and with the same labels as Settings →
 * Model. Levels come from the picked model's `model.options` capabilities, so
 * a model that cannot reason shows nothing and one that declares its own
 * levels offers only those.
 */

import {
  catalogProviderMatches,
  DEFAULT_REASONING_EFFORT,
  REASONING_EFFORTS,
  type ReasoningEffort,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  useI18n
} from '@hermes/plugin-sdk'

import { labeled } from './dialog-parts'
import { useModelOptions } from './model-picker'
import type { RosterRow } from './types'

/** The reasoning fields of one `model.options` capabilities entry. */
export interface ModelReasoningCaps {
  can_disable_reasoning?: boolean | null
  reasoning?: boolean | null
  reasoning_efforts?: null | readonly string[]
}

const isLevel = (value: string): value is ReasoningEffort => (REASONING_EFFORTS as readonly string[]).includes(value)

/** The select's levels: the model's declared ones when it declares any, else
 *  all of Hermes'; `none` (Off) unless the model says thinking can't be off. */
export function reasoningChoices(caps?: ModelReasoningCaps | null): string[] {
  const declared = caps?.reasoning_efforts
  const levels = declared?.length ? REASONING_EFFORTS.filter(level => declared.includes(level)) : [...REASONING_EFFORTS]

  return caps?.can_disable_reasoning === false ? levels : ['none', ...levels]
}

interface ReasoningEffortFieldProps {
  bot?: null | RosterRow
  model: string
  onChange: (effort: string) => void
  provider: string
  /** The stored level; '' = unset, which runs at the default level. */
  value: string
}

export function ReasoningEffortField({ bot = null, model, onChange, provider, value }: ReasoningEffortFieldProps) {
  const { t } = useI18n()
  const { data } = useModelOptions(bot)
  const row = (data?.providers || []).find(p => p?.slug && catalogProviderMatches(p, provider))
  const caps = model ? row?.capabilities?.[model] : undefined

  if (caps?.reasoning === false) {
    return null
  }

  const current = value.trim().toLowerCase() || DEFAULT_REASONING_EFFORT
  const choices = reasoningChoices(caps)
  const options = choices.includes(current) ? choices : [...choices, current]
  const m = t.settings.model

  return labeled(
    m.reasoning,
    <Select onValueChange={onChange} value={current}>
      <SelectTrigger aria-label={m.reasoning} className="h-8 rounded-md">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {options.map(level => (
          <SelectItem key={level} value={level}>
            {level === 'none' ? m.reasoningOff : isLevel(level) ? t.shell.modelOptions[level] : level}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}
