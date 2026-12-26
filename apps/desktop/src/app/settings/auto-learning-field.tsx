import type { HermesConfigRecord } from '@/types/hermes'

import { useAutoLearningCopy } from './auto-learning-copy'
import { ConfigField, type ConfigFieldProps } from './config-field'
import { getNested } from './helpers'

export const AUTO_LEARNING_KEY = 'auxiliary.background_review.level'

const LEVELS = ['low', 'medium', 'high'] as const
type Level = (typeof LEVELS)[number]

// Mirrors `parse_review_level` (agent/review_levels.py): anything unknown runs as `high`.
function reviewLevel(value: unknown): Level {
  const word = String(value ?? '')
    .trim()
    .toLowerCase()

  return LEVELS.find(level => level === word) ?? 'high'
}

// Mirrors `is_truthy_value(enabled, default=True)` (utils/env.py), which decides whether a review runs.
function reviewsEnabled(value: unknown): boolean {
  if (value === undefined || value === null) {
    return true
  }

  return typeof value === 'string' ? ['1', 'true', 'yes', 'on'].includes(value.trim().toLowerCase()) : Boolean(value)
}

interface AutoLearningFieldProps extends ConfigFieldProps {
  config: HermesConfigRecord
}

/** How readily the automatic background review saves memories and skills. */
export function AutoLearningField({ config, value, ...props }: AutoLearningFieldProps) {
  const copy = useAutoLearningCopy()
  const level = reviewLevel(value)
  const enabled = reviewsEnabled(getNested(config, 'auxiliary.background_review.enabled'))

  return (
    <ConfigField
      {...props}
      descriptionOverride={enabled ? copy.descriptions[level] : copy.disabled}
      enumOptions={[...LEVELS]}
      optionHints={copy.hints}
      optionLabels={copy.labels}
      value={level}
    />
  )
}
