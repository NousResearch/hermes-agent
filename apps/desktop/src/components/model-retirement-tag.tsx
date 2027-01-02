import { modelRetirement } from '@hermes/shared'
import type { ReactElement } from 'react'

import { Badge } from '@/components/ui/badge'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'

/** `tag` ("Retiring") and `detail` ("Retires Jan 8, 2027") for a published retirement day
 *  (`YYYY-MM-DD`), or null without a valid one. */
export function useModelRetirement(day?: string): null | { detail: string; tag: string } {
  const { locale, t } = useI18n()
  const copy = t.shell.modelMenu
  const retirement = modelRetirement(day, locale)

  if (!retirement) {
    return null
  }

  return retirement.past
    ? { detail: copy.retiredOn(retirement.date), tag: copy.retired }
    : { detail: copy.retiresOn(retirement.date), tag: copy.retiring }
}

/** Muted tag for a picker row, with the date on hover; nothing without a valid day. */
export function ModelRetirementTag({ day }: { day?: string }): null | ReactElement {
  const retirement = useModelRetirement(day)

  return (
    retirement && (
      <Tip label={retirement.detail}>
        <Badge className="shrink-0 font-sans" data-testid="model-retiring" size="xs" variant="muted">
          {retirement.tag}
        </Badge>
      </Tip>
    )
  )
}
