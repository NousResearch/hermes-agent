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
 * than imitated locally, and organisation tag rules are quoted because the server applies them to
 * actions it has never listed.
 */
export function FutureActionsNote({ appName, future, presets = false }: FutureActionsNoteProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const tags = (raw: readonly string[]) =>
    raw.map(tag => tagCopy(vocabularyTag(tag), t.connectorsPage.vocabulary).label).join(', ')

  const lines = [
    copy.tools.futureArriveOn(appName),
    copy.tools.futureNoReview,
    presets ? copy.tools.futurePresets : null,
    ...(future.rulesKnown
      ? [
          ...future.orgAllowsOnly.map(layer => copy.tools.futureOrgAllowsOnly(tags(layer))),
          future.orgBlocks.length > 0 ? copy.tools.futureOrgBlocks(tags(future.orgBlocks)) : null
        ]
      : [copy.tools.futureRulesUnknown])
  ].filter((line): line is string => line !== null)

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
