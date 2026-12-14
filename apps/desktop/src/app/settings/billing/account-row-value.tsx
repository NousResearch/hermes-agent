import { Button } from '@/components/ui/button'
import { ExternalLink } from '@/lib/icons'

import { Pill } from '../primitives'

import { externalActionLabel, openExternal } from './open-external'
import type { BillingAccountRowView } from './use-billing-state'

export function RowValue({ row }: { row: BillingAccountRowView }) {
  // Destructure to a const so narrowing survives into the onClick closure below.
  const { action } = row

  // Rendered as a ListRow `action`; the row owns wrapping and alignment.
  return (
    <>
      {row.value && (
        <span className="min-w-0 truncate text-[length:var(--conversation-text-font-size)] font-normal text-foreground">
          {row.value}
        </span>
      )}
      {row.pill && <Pill tone={row.pill.tone}>{row.pill.label}</Pill>}
      {action && (
        <Button
          disabled={action.disabled}
          onClick={action.disabled ? undefined : () => openExternal(action.url)}
          size="sm"
          type="button"
          variant="outline"
        >
          {!action.disabled && action.url ? externalActionLabel(action.label) : action.label}
          {!action.disabled && action.url && <ExternalLink className="size-3.5" />}
        </Button>
      )}
    </>
  )
}
