import { useId, useState } from 'react'

import { Switch } from '@/components/ui/switch'

import type { LocalToolsModel } from './redesign/connection-sheet-parts'
import { useConnectionsCopy } from './redesign/connections-copy'
import type { ToolRowModel } from './types'

export interface NewToolsPolicyProps {
  disabled?: boolean
  /** Whether the editor shows a tool on right now: the switch rewrites THAT set, because the saved
   *  filter the rows were read from lags a save that just landed. */
  isOn: (slug: string) => boolean
  rows: readonly ToolRowModel[]
  tools: LocalToolsModel
}

/**
 * What happens to tools an MCP server adds later, beside the per-tool switches. Off keeps the current
 * on/off set as an allowlist (`tools.include`), so a new tool stays off until someone turns it on;
 * on keeps it as a denylist (`tools.exclude`). Rows the administrator locked are left out: the
 * managed exclusion holds whatever this profile writes.
 */
export function NewToolsPolicy({ disabled = false, isOn, rows, tools }: NewToolsPolicyProps) {
  const copy = useConnectionsCopy()
  const id = useId()
  const [pending, setPending] = useState(false)
  const autoOn = !tools.reviewNewTools

  const change = async (next: boolean) => {
    setPending(true)

    try {
      const off = rows.filter(row => row.lockedBy === null && !isOn(row.slug)).map(row => row.slug)
      await tools.setReviewNewTools(!next, off)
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
        disabled={disabled || pending || tools.pending}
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
