import { useStore } from '@nanostores/react'
import { useId } from 'react'

import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import { $activeProfile } from '@/store/profile'
import type { HermesConfigRecord } from '@/types/hermes'

import { ListRow } from './primitives'
import {
  isResponseStyleCustomized,
  RESPONSE_STYLE_LEVELS,
  RESPONSE_STYLE_TRAITS,
  responseStyleLevel,
  type ResponseStyleTrait,
  withResponseStyle,
  withResponseStyleReset
} from './response-style'

interface ResponseStyleFieldProps {
  config: HermesConfigRecord
  onConfigChange: (next: HermesConfigRecord) => void
  /** The profile the page's "Applies to" names; unset follows the active profile. */
  profileName?: null | string
}

/** `display.response_style.*`: four independent Less / Default / More controls beside the
 *  personality picker. Every write goes through the page draft, so it lands on the selected
 *  profile and reaches new chats only; the personality text, SOUL and model stay as they are. */
export function ResponseStyleField({ config, onConfigChange, profileName }: ResponseStyleFieldProps) {
  const { t } = useI18n()
  const r = t.settings.personalities.responseStyle
  const activeProfile = useStore($activeProfile)
  const customized = isResponseStyleCustomized(config)

  return (
    <ListRow
      action={
        <Button
          aria-label={r.resetLabel}
          disabled={!customized}
          onClick={() => onConfigChange(withResponseStyleReset(config))}
          size="inline"
          variant="textStrong"
        >
          {r.reset}
        </Button>
      }
      below={
        <div className="mt-3 grid gap-3" data-slot="response-style-traits">
          {RESPONSE_STYLE_TRAITS.map(trait => (
            <TraitRow config={config} key={trait} onConfigChange={onConfigChange} trait={trait} />
          ))}
        </div>
      }
      description={r.scope(profileName || activeProfile)}
      id="setting-field-display.response_style"
      title={r.title}
      wide
    />
  )
}

function TraitRow({
  config,
  onConfigChange,
  trait
}: {
  config: HermesConfigRecord
  onConfigChange: (next: HermesConfigRecord) => void
  trait: ResponseStyleTrait
}) {
  const { t } = useI18n()
  const r = t.settings.personalities.responseStyle
  const labelId = useId()
  const hintId = useId()

  return (
    <div className="flex flex-wrap items-center justify-between gap-2" data-trait={trait}>
      <div className="min-w-0">
        <div className="text-[length:var(--conversation-caption-font-size)] text-foreground" id={labelId}>
          {r.traits[trait].label}
        </div>
        <div className="text-xs text-(--ui-text-tertiary)" id={hintId}>
          {r.traits[trait].hint}
        </div>
      </div>
      <div aria-describedby={hintId} aria-labelledby={labelId} role="group">
        <SegmentedControl
          onChange={level => onConfigChange(withResponseStyle(config, trait, level))}
          options={RESPONSE_STYLE_LEVELS.map(level => ({ id: level, label: r.levels[level] }))}
          value={responseStyleLevel(config, trait)}
        />
      </div>
    </div>
  )
}
