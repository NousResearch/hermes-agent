import { useMemo } from 'react'

import { Button } from '@/components/ui/button'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'

import type { McpServersController } from '../mcp/use-mcp-servers'

import {
  connectorFutureActions,
  type ConnectorPolicyView,
  connectorToolRows,
  memberDisabledTools,
  memberRevision,
  orgLockedTools
} from './data/join'
import { useConnectorToolsSave } from './data/mutations'
import type { ConnectorToolsView } from './data/queries'
import { localServerName } from './derive'
import { availableQuickActions, conflictDifference, isTinyConnector, toolRows } from './derive-tools'
import { FutureActionsNote } from './future-actions-note'
import { NewToolsPolicy } from './new-tools-policy'
import { useLocalTools } from './redesign/connection-sheet-parts'
import { useConnectionsCopy } from './redesign/connections-copy'
import { ToolsList } from './tools-list'
import type { ConnectorCardModel, ToolInput } from './types'
import { useToolsEditor } from './use-tools-editor'

export interface HostedToolsPanelProps {
  card: ConnectorCardModel
  disabledTools?: readonly string[]
  onDisconnect: () => void
  onRetryRules?: () => void
  onSignIn: () => void
  policy: ConnectorPolicyView
  readOnly?: boolean
  rulesReadable?: boolean
  rulesSignedOut?: boolean
  scope: ProfileScope
  tools: ConnectorToolsView
}

export function HostedToolsPanel({
  card,
  disabledTools = [],
  onDisconnect,
  onRetryRules,
  onSignIn,
  policy,
  readOnly = false,
  rulesReadable = true,
  rulesSignedOut = false,
  scope,
  tools
}: HostedToolsPanelProps) {
  const saver = useConnectorToolsSave(scope, card.slug, memberRevision(policy))

  const rows = useMemo(
    () =>
      readOnly ? toolRows(tools.tools, new Set(disabledTools)) : connectorToolRows(policy, card.slug, tools.tools),
    [card.slug, disabledTools, policy, readOnly, tools.tools]
  )

  const savedDisabled = useMemo(
    () => (readOnly ? [...disabledTools] : [...memberDisabledTools(policy, card.slug)]),
    [card.slug, disabledTools, policy, readOnly]
  )

  const editor = useToolsEditor({
    editorKey: card.slug,
    onSave: saver.onSave,
    savedDisabled,
    status: tools.status,
    tools: rows
  })

  const future = useMemo(() => connectorFutureActions(policy, rulesReadable), [policy, rulesReadable])
  const ready = tools.status === null && rows.length > 0
  // The same rule ToolsList uses to draw the preset chips: a tiny or frozen list shows none.
  const presets = !readOnly && !isTinyConnector(rows) && availableQuickActions(rows).length > 1

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ToolsList
        appOff={card.state === 'off'}
        conflict={saver.theirs ? conflictDifference(saver.theirs, editor.local) : undefined}
        connectorName={card.name}
        editor={editor}
        listKey={card.slug}
        onReload={saver.reload}
        onRemove={onDisconnect}
        onRetry={tools.retry}
        onRetryRules={onRetryRules}
        onSignIn={onSignIn}
        preview={!settled(card.ways.hosted)}
        readOnly={readOnly}
        rulesSignedOut={rulesSignedOut}
        signedOut={tools.signedOut}
        tools={rows}
        unknown={!rulesReadable}
      />
      {ready ? (
        <FutureActionsNote appName={card.name} future={future} presets={presets} />
      ) : null}
    </div>
  )
}

const settled = (way: ConnectorCardModel['ways']['hosted']): boolean =>
  way !== null && way.connected && (way.state === 'connected' || way.state === 'off')

export interface LocalToolsPanelProps {
  card: ConnectorCardModel
  controller: McpServersController
  onOpenPlugins?: () => void
  onRemove: () => void
  readOnly?: boolean
}

/** One agent's tools for a local MCP server, config-owned or plugin-provided: both save to this profile's
 *  config (`mcp_servers.<name>.tools` / `plugins.mcp_tools.<name>`), never into the plugin package. */
export function LocalToolsPanel({ card, controller, onOpenPlugins, onRemove, readOnly = false }: LocalToolsPanelProps) {
  const { t } = useI18n()
  const copy = useConnectionsCopy()
  const name = localServerName(card)
  const plugin = card.plugin
  const local = useLocalTools(controller, card, true)
  const tools = useMemo(() => [...local.rows], [local.rows])

  const editor = useToolsEditor({
    editorKey: name,
    onSave: local.onSave,
    savedDisabled: local.savedDisabled,
    status: local.status,
    tools
  })

  const ready = local.status === null && tools.length > 0
  const onCount = tools.filter(tool => editor.isOn(tool.slug)).length

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {plugin !== undefined || (ready && !readOnly) ? (
        <div className="flex shrink-0 items-center gap-2 border-b border-(--ui-stroke-tertiary) px-3.5 py-1.5">
          <span className="min-w-0 flex-1 text-[0.7rem] text-(--ui-text-tertiary)">
            {[
              plugin !== undefined ? t.connectorsPage.dialog.providedByPlugin(plugin) : null,
              ready && !readOnly ? copy.tools.pageSummaryLocal(onCount, tools.length) : null,
              plugin !== undefined && !readOnly ? copy.tools.pluginKeepsChoices(plugin) : null
            ]
              .filter(Boolean)
              .join(' ')}
          </span>
          {plugin !== undefined && onOpenPlugins ? (
            <Button onClick={onOpenPlugins} size="inline" variant="textStrong">
              {t.connectorsPage.dialog.openPlugins}
            </Button>
          ) : null}
        </div>
      ) : null}

      <ToolsList
        connectorName={card.name}
        editor={editor}
        listKey={name}
        onReload={() => void controller.runProbe(name, { refresh: true })}
        onRemove={plugin === undefined ? onRemove : undefined}
        onRetry={() => void controller.runProbe(name)}
        preview={card.state !== 'connected'}
        readOnly={readOnly}
        tools={tools}
      />

      {ready ? (
        <NewToolsPolicy disabled={readOnly || editor.dirty} isOn={editor.isOn} rows={tools} tools={local} />
      ) : null}
    </div>
  )
}

export function orgDisabledCount(policy: ConnectorPolicyView, slug: string, tools: readonly ToolInput[]): number {
  return orgLockedTools(policy, slug, tools).size
}
