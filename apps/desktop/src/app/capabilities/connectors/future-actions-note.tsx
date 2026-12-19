import { useI18n } from '@/i18n'

import type { HostedFutureActions } from './derive-tools'
import { tagCopy, vocabularyTag } from './hint-vocabulary'
import { useConnectionsCopy } from './redesign/connections-copy'

export interface FutureActionsNoteProps {
  appName: string
  future: HostedFutureActions
  /** Whether the presets (Read only, No destructive) are offered beside this note. */
  presets?: boolean
}

/**
 * What a hosted app's future actions do, beside the per-action switches and presets. Only what the
 * hosted policy enforces is stated: new actions arrive on, review-before-on is marked unsupported rather
 * than imitated locally, and organisation tag rules lead because the server applies them to actions it
 * has never listed. Unreadable rules make the outcome unknown, so the note says that instead.
 */
export function FutureActionsNote({ appName, future, presets = false }: FutureActionsNoteProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const tags = (raw: readonly string[]) =>
    raw.map(tag => tagCopy(vocabularyTag(tag), t.connectorsPage.vocabulary).label).join(', ')

  // Lead with the rule that actually decides a new action; never say "they turn on" and then take it back.
  const lead = !future.rulesKnown
    ? [copy.tools.futureRulesUnknown(appName)]
    : future.orgAllowsOnly.length > 0
      ? [
          ...future.orgAllowsOnly.map(layer => copy.tools.futureOrgAllowsOnly(appName, tags(layer))),
          future.orgBlocks.length > 0 ? copy.tools.futureOrgBlocksToo(tags(future.orgBlocks)) : null
        ]
      : [
          future.orgBlocks.length > 0
            ? copy.tools.futureOrgBlocks(appName, tags(future.orgBlocks))
            : copy.tools.futureArriveOn(appName)
        ]

  const lines = [...lead, copy.tools.futureNoReview, presets ? copy.tools.futurePresets : null].filter(
    (line): line is string => line !== null
  )

  return (
    <div
      className="grid shrink-0 gap-0.5 border-t border-(--ui-stroke-tertiary) px-3.5 py-2"
      data-review-supported="false"
      data-slot="future-actions-note"
    >
      <p className="text-[0.75rem] text-(--ui-text-secondary)">{copy.tools.futureTitle}</p>
      {lines.map(line => (
        <p className="text-[0.7rem] text-(--ui-text-tertiary)" key={line}>
          {line}
        </p>
      ))}
    </div>
  )
}
