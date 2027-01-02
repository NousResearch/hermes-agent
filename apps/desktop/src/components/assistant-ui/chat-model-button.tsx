import { useStore } from '@nanostores/react'
import { useQueryClient } from '@tanstack/react-query'
import { type ReactNode, useCallback, useLayoutEffect, useRef } from 'react'

import { usePaneGatedMenu } from '@/app/chat/composer/use-pane-gated-menu'
import { useSessionView } from '@/app/chat/session-view'
import type { TranscriptChat } from '@/app/chat/use-transcript-owner'
import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { ModelMenuCloseContext, ModelMenuPanel } from '@/app/shell/model-menu-panel'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import { displayModelName } from '@/lib/model-status-label'
import { useMachineState } from '@/store/machine-status'
import { requestForSessionProfile } from '@/store/session-request-router'
import { usePortalShell } from '@/store/shell-variant'
import { $unansweredChanges, unansweredKey } from '@/store/unanswered-changes'

import { settingDirectiveCopy } from './setting-directive-copy'

const noAmbientRoute = () => Promise.reject(new Error('A chat always names its own route'))

/** The button whose open menu is being unmounted in this very commit: its chat, and which of that chat's buttons. */
let handedOver: null | string = null

const buttonPlace = (root: HTMLElement | null, runtimeId: string) =>
  `${runtimeId}:${[...document.querySelectorAll(`[data-model-chat="${CSS.escape(runtimeId)}"]`)].indexOf(root!)}`

/** A finished reply is redrawn under its saved id a moment after it lands, which would shut a list the user
 *  just opened. The row that replaces it in the same commit opens it again. */
function useMenuSurvivesRedraw(runtimeId: string, open: boolean, setOpen: (open: boolean) => void) {
  const rootRef = useRef<HTMLDivElement>(null)
  const openPlace = useRef<null | string>(null)

  // Read while open: by the time this row goes, the buttons beside it may be gone already.
  useLayoutEffect(() => {
    openPlace.current = open ? buttonPlace(rootRef.current, runtimeId) : null
  }, [open, runtimeId])

  useLayoutEffect(() => {
    if (handedOver !== null && handedOver === buttonPlace(rootRef.current, runtimeId)) {
      handedOver = null
      setOpen(true)
    }

    return () => {
      if (openPlace.current) {
        handedOver = openPlace.current
        queueMicrotask(() => (handedOver = null))
      }
    }
  }, [runtimeId, setOpen])

  return rootRef
}

/**
 * `::setting{key="model"}` inside a chat: the composer's own model menu, for the chat that holds the text. The
 * reply only places the button. What it shows is that chat's model now, the list is the picker's, and only a
 * pick the user makes there switches anything: this chat, on its own machine, never the default of new ones.
 */
export function ChatModelButton({ chat, defaultLink }: { chat: TranscriptChat; defaultLink: ReactNode }) {
  const { modelOwner, route, runtimeId } = chat
  const { locale } = useI18n()
  const copy = settingDirectiveCopy(locale)
  const portal = usePortalShell()
  const model = useStore(useSessionView().$model)
  // The chat's own machine, like the message box: the window's can be up while this one is not.
  const reachable = useMachineState(route.connectionId) === 'open'
  const waiting = useStore($unansweredChanges).includes(unansweredKey('message-box', runtimeId))
  const menu = usePaneGatedMenu({ keepsKeyboard: true, shut: !reachable || waiting })
  const { setOpen } = menu
  const rootRef = useMenuSurvivesRedraw(runtimeId, menu.open, setOpen)

  const request = useCallback(
    <T,>(method: string, params?: Record<string, unknown>) =>
      requestForSessionProfile<T>(route, noAmbientRoute, method, params),
    [route]
  )

  const { selectModel } = useModelControls({
    cacheOwnerConnectionId: modelOwner.connectionId,
    cacheProfile: modelOwner.profile,
    chatOnly: true,
    queryClient: useQueryClient(),
    requestGateway: request,
    setupProfile: route.profile
  })

  return (
    <div
      className="my-2 flex max-w-full flex-col items-start gap-1.5"
      data-model-chat={runtimeId}
      data-slot="chat-model"
      ref={rootRef}
    >
      <DropdownMenu modal={!portal} onOpenChange={menu.setOpen} open={menu.open}>
        <DropdownMenuTrigger asChild>
          <Button
            className="max-w-full shrink [--portal-focus-ring-offset:var(--portal-focus-ring-inset)]!"
            data-runtime-id={runtimeId}
            disabled={!reachable}
            variant="outline"
          >
            {copy.chooseModel}
            {model && (
              <span className="min-w-0 truncate font-normal text-(--ui-text-tertiary)">{displayModelName(model)}</span>
            )}
            <ChevronDown className="size-3 opacity-50" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-72 p-0" data-model-picker-surface="true">
          <ModelMenuCloseContext.Provider value={() => menu.setOpen(false)}>
            <ModelMenuPanel
              chatOnly
              onSelectModel={pick => (pick.sessionId === runtimeId ? selectModel(pick) : Promise.resolve(false))}
              ownerConnectionId={modelOwner.connectionId}
              profile={modelOwner.profile}
              requestGateway={request}
              setupProfile={route.profile}
            />
          </ModelMenuCloseContext.Provider>
        </DropdownMenuContent>
      </DropdownMenu>
      <div className="text-xs text-(--ui-text-tertiary)">
        {copy.onlyThisChat} {defaultLink}
      </div>
    </div>
  )
}
