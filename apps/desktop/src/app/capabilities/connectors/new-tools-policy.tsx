import { useId, useState } from 'react'

import { Switch } from '@/components/ui/switch'

import type { LocalToolsModel } from './redesign/connection-sheet-parts'
import { useConnectionsCopy } from './redesign/connections-copy'

/**
 * What happens to tools an MCP server adds later, beside the per-tool switches. Off keeps the saved
 * on/off set as an allowlist (`tools.include`), so a new tool stays off until someone turns it on;
 * on keeps it as a denylist (`tools.exclude`). Only the saved set is rewritten, never unsaved edits.
 */
export function NewToolsPolicy({ disabled = false, tools }: { disabled?: boolean; tools: LocalToolsModel }) {
  const copy = useConnectionsCopy()
  const id = useId()
  const [pending, setPending] = useState(false)
  const autoOn = !tools.reviewNewTools

  const change = async (next: boolean) => {
    setPending(true)

    try {
      await tools.setReviewNewTools(!next, [...tools.savedDisabled])
    } finally {
      setPending(false)
    }
  }

  return (
    <div
      className="flex shrink-0 items-start gap-2.5 border-t border-(--ui-stroke-tertiary) px-3.5 py-2"
      data-slot="new-tools-policy"
    >
      <Switch
        aria-describedby={`${id}-hint`}
        checked={autoOn}
        disabled={disabled || pending}
        id={id}
        onCheckedChange={next => void change(next)}
      />
      <div className="min-w-0 flex-1">
        <label className="block text-[0.75rem] text-(--ui-text-secondary)" htmlFor={id}>
          {copy.tools.newToolsSwitch}
        </label>
        <p className="text-[0.7rem] text-(--ui-text-tertiary)" id={`${id}-hint`}>
          {autoOn ? copy.tools.newToolsAuto : copy.tools.newToolsReview}
        </p>
      </div>
    </div>
  )
}
