import type { ModelOptionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useChatSetupOwner } from '@/app/chat/use-chat-owner'
import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, dropdownMenuRow } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { modelOptionsQueryKey, requestModelOptions } from '@/lib/model-options'
import { cn } from '@/lib/utils'
import { $composerReasoningEffort } from '@/store/composer-reasoning-effort'
import { composerSpeed } from '@/store/composer-speed'
import { $currentModelSource } from '@/store/session'

import { LocalSetupMenuRow } from './local-setup-menu-row'
import { ModelCatalogMenu } from './model-catalog-menu'
import { type ModelMenuHostProps, useModelMenuController } from './use-model-menu-controller'

export { ModelMenuCloseContext } from './model-catalog-menu'
export type { ModelSelection } from './use-model-menu-controller'

interface ModelMenuPanelProps extends ModelMenuHostProps {
  setupProfile?: string
  /** Drop the sticky composer pick so new chats follow Settings → Model. */
  onFollowDefaultModel?: () => void
}

/** Whose setup this menu opens: a primary chat's own agent, which the window may not be on; a tile's menu is
 *  already given its owner. */
function useSetupOwner(ownerConnectionId: string | undefined, profile: string, setupProfile: string | undefined) {
  const view = useSessionView()
  const chat = useChatSetupOwner(useStore(view.$storedId), ownerConnectionId, profile)

  return view.kind === 'primary' ? chat : { connectionId: ownerConnectionId, profile: setupProfile ?? profile }
}

/**
 * The composer's model menu: `ModelCatalogMenu` (the shared renderer) plus the
 * controller that gives a selection its meaning HERE (`useModelMenuController`).
 */
export function ModelMenuPanel({ onFollowDefaultModel, ...props }: ModelMenuPanelProps) {
  const { gateway, ownerConnectionId, profile = 'default', requestGateway } = props
  const { t } = useI18n()
  const copy = t.shell.modelMenu
  const [refreshing, setRefreshing] = useState(false)
  const queryClient = useQueryClient()
  const view = useSessionView()
  const setupOwner = useSetupOwner(ownerConnectionId, profile, props.setupProfile)
  const modelSource = useStore($currentModelSource)
  const { activeSessionId, controller } = useModelMenuController(props)
  const effortPick = useStore($composerReasoningEffort)
  const speedPick = useStore(composerSpeed.$pick)

  // A draft whose next session.create ships a pick instead of the Settings default (#107410): the model
  // (the pill's pin dot), or an effort or speed, which outlive a new main model.
  const pinnedDraft =
    view.kind === 'primary' && !activeSessionId && (modelSource === 'manual' || Boolean(effortPick || speedPick))

  // Explicit "Refresh Models": re-fetch the catalog with refresh:true so the
  // backend busts its 1h provider-model disk cache and re-pulls each provider's
  // live list. Fixes live-only models (e.g. OpenCode Zen free tier) vanishing
  // when the cache expires and falls back to the curated static list.
  const refreshModels = async () => {
    if (refreshing) {
      return
    }

    setRefreshing(true)

    try {
      const queryKey = modelOptionsQueryKey(profile, activeSessionId, ownerConnectionId)

      const next = await requestModelOptions({
        gateway,
        profile,
        refresh: true,
        request: requestGateway,
        sessionId: activeSessionId
      })

      // The refreshed catalog is a hint list, never a reason to move the pick:
      // a custom slug the row lacks is still what the user selected.
      queryClient.setQueryData<ModelOptionsResult>(queryKey, next)
    } catch {
      // Network/backend hiccup — fall back to a plain invalidate so the next
      // open re-fetches (still cached, but no worse than before).
      void queryClient.invalidateQueries({ queryKey: ['model-options'] })
    } finally {
      setRefreshing(false)
    }
  }

  return (
    <ModelCatalogMenu
      controller={controller}
      footer={
        <>
          {pinnedDraft && onFollowDefaultModel && (
            <DropdownMenuItem
              className={cn(dropdownMenuRow, 'text-(--ui-text-tertiary)')}
              onSelect={onFollowDefaultModel}
            >
              <Codicon name="discard" size="0.75rem" />
              {copy.followDefault}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem
            className={cn(dropdownMenuRow, 'text-(--ui-text-tertiary)')}
            disabled={refreshing}
            onSelect={event => {
              event.preventDefault()
              void refreshModels()
            }}
          >
            <Codicon name="sync" size="0.75rem" spinning={refreshing} />
            {copy.refreshModels}
          </DropdownMenuItem>
        </>
      }
      gateway={gateway}
      header={<LocalSetupMenuRow owner={setupOwner} />}
      includeMoa
      ownerConnectionId={ownerConnectionId}
      profile={profile}
      request={requestGateway}
      sessionId={activeSessionId}
      setupOwner={setupOwner}
    />
  )
}
