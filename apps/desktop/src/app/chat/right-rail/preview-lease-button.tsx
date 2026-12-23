/**
 * Take control / hand back for a Browser tab an agent is working in.
 *
 * Shown only while some agent's turn holds this tab (or the user holds it):
 * the glyph names the current owner, and pressing it moves the tab between
 * the agent and the user. See `store/preview-lease.ts` for what each side
 * means to the agent's next action.
 */

import { useStore } from '@nanostores/react'
import type { ComponentType, ReactNode } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { $browserPages } from '@/store/preview'
import {
  $heldPreviewTabs,
  $previewAgentLeases,
  handBackPreviewTab,
  pageOrigin,
  takeControlOfPreviewTab
} from '@/store/preview-lease'

interface GlyphProps {
  active?: boolean
  icon: ReactNode
  label: string
  onSelect: () => void
}

export function PreviewLeaseButton({
  glyph: Glyph,
  tabId,
  url
}: {
  glyph: ComponentType<GlyphProps>
  tabId: string
  url: string
}) {
  const { t } = useI18n()
  const copy = t.preview.web
  const leases = useStore($previewAgentLeases)
  const held = useStore($heldPreviewTabs).has(tabId)
  const pageUrl = useStore($browserPages)[tabId]?.url ?? url
  const agentHere = [...leases.values()].includes(tabId)

  if (held) {
    return (
      <span data-preview-lease="user">
        <Glyph
          active
          icon={<Codicon name="debug-continue" size="0.8125rem" />}
          label={copy.agentHandBack}
          onSelect={() => handBackPreviewTab(tabId)}
        />
      </span>
    )
  }

  if (!agentHere) {
    return null
  }

  return (
    <span className="inline-flex items-center gap-1" data-preview-lease="agent">
      <span className="hidden text-[0.625rem] font-medium text-(--ui-text-subtle) sm:inline">
        {copy.agentLeaseWorking}
      </span>
      <Glyph
        icon={<Codicon name="debug-pause" size="0.8125rem" />}
        label={copy.agentTakeControl}
        onSelect={() => takeControlOfPreviewTab(tabId, pageOrigin(pageUrl))}
      />
    </span>
  )
}
