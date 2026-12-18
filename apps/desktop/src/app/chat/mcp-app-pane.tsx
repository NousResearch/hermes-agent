/**
 * MCP APP SIDE PANEL — one MCP App view kept open beside the chat, through the
 * same pane host as route and session tiles. The view renders in the same
 * isolated frame as the inline card; the panel adds a binding header and the
 * offer strip: context the view hands over waits here until the user adds it
 * to the composer as an editable, removable chip.
 */

import { useStore } from '@nanostores/react'
import { useCallback } from 'react'

import { McpAppCard } from '@/components/assistant-ui/tool/mcp-app-card'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import {
  $mcpAppContextOffer,
  $mcpAppPanel,
  $mcpAppPanels,
  acceptMcpAppContextOffer,
  closeMcpAppPanel,
  dismissMcpAppContextOffer,
  offerMcpAppContext
} from '@/store/mcp-app-panel'

import { paneMirror } from './pane-mirror'

export const MCP_APP_PANE_PREFIX = 'mcp-app'

function McpAppPanelBody() {
  const { t } = useI18n()
  const copy = t.assistant.tool
  const binding = useStore($mcpAppPanel)
  const offer = useStore($mcpAppContextOffer)
  const viewToken = binding?.viewToken ?? ''
  // Pinned to this view's token: a frame left over from another view can't offer.
  const onContextOffer = useCallback((text: string) => void offerMcpAppContext(viewToken, text), [viewToken])

  if (!binding) {
    return null
  }

  const pending = offer?.viewToken === binding.viewToken ? offer : null

  return (
    <div className="flex h-full min-h-0 flex-col" data-mcp-app-panel={binding.viewToken} data-slot="mcp-app-panel">
      <div className="flex items-center gap-2 border-b border-(--ui-stroke-tertiary) px-3 py-2">
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium" data-slot="mcp-app-panel-server">
            {binding.serverLabel}
          </div>
          <div className="truncate text-xs text-(--ui-text-tertiary)">{copy.mcpAppPanelBound}</div>
        </div>
        <Button data-slot="mcp-app-panel-close" onClick={closeMcpAppPanel} size="xs" variant="ghost">
          {copy.mcpAppPanelClose}
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-auto px-2">
        <McpAppCard
          key={binding.viewToken}
          mcpApp={{ resource_uri: binding.resourceUri, view_token: binding.viewToken }}
          onContextOffer={onContextOffer}
          owner={{ connectionId: binding.connectionId, profile: binding.profile }}
          sessionId={binding.sessionId}
          storedId={binding.storedId}
        />
      </div>
      {pending && (
        <div className="border-t border-(--ui-stroke-tertiary) px-3 py-2" data-slot="mcp-app-offer">
          <div className="text-xs font-medium">{copy.mcpAppOfferTitle}</div>
          <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap rounded bg-(--ui-surface-secondary,transparent) p-2 text-xs">
            {pending.text}
          </pre>
          <div className="mt-2 flex justify-end gap-1.5">
            <Button data-slot="mcp-app-offer-dismiss" onClick={dismissMcpAppContextOffer} size="xs" variant="ghost">
              {copy.mcpAppOfferDismiss}
            </Button>
            <Button data-slot="mcp-app-offer-add" onClick={() => acceptMcpAppContextOffer()} size="xs">
              {copy.mcpAppOfferAdd}
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}

const mirrorMcpAppPanel = paneMirror({
  source: $mcpAppPanels,
  key: binding => binding.viewToken,
  prefix: MCP_APP_PANE_PREFIX,
  minWidth: '20rem',
  title: () => $mcpAppPanel.get()?.serverLabel ?? 'MCP App',
  render: () => <McpAppPanelBody />,
  close: () => closeMcpAppPanel()
})

/** Keep the side panel's pane mirroring `$mcpAppPanel`. Call once from the root. */
export function watchMcpAppPanel() {
  mirrorMcpAppPanel()
}
