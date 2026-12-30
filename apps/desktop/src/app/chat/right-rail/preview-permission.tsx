import { type KeyboardEvent, type RefObject, useEffect, useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { notify } from '@/store/notifications'
import type { CaptureUse } from '@/store/preview-captures'

import type { PreviewCapture, PreviewPermissionEvent } from '../../../../electron/preview-guest-permissions'

import { captureIcon } from './preview-capture-button'
import type { OffscreenGuest } from './preview-guest-offscreen'
import { type GuestPromptBridge, useGuestPrompt } from './preview-guest-prompt'

/** A page picks the moment it asks, so it could time the prompt under a click meant for the page. */
const SETTLE_MS = 500

const bridge: GuestPromptBridge<PreviewPermissionEvent> = {
  refuse: (webContentsId, id) => void window.hermesDesktop?.answerPreviewPermission?.(webContentsId, id, null),
  subscribe: callback => window.hermesDesktop?.onPreviewPermission?.(callback)
}

const captureUse = (kinds: PreviewCapture[] = []): CaptureUse | null => (kinds.length > 1 ? 'both' : (kinds[0] ?? null))

/** What the page in `webviewRef` asks to use, and what it was given. */
export function usePreviewPermission(webviewRef: RefObject<null | OffscreenGuest>, tabId = '') {
  const { t } = useI18n()
  const [event, setEvent] = useGuestPrompt(webviewRef, bridge)
  const refusedBySystem = event?.systemRefused ? t.preview.web.permissionSystemRefused : null

  useEffect(() => {
    if (refusedBySystem) {
      notify({ kind: 'warning', message: refusedBySystem })
    }
  }, [refusedBySystem])

  const answer = (allow: boolean) => {
    if (event?.request) {
      setEvent({ ...event, request: null })
      void window.hermesDesktop?.answerPreviewPermission?.(event.webContentsId, event.request.id, allow)
    }
  }

  return {
    answer,
    inUse: captureUse(event?.inUse),
    request: event?.request ?? null,
    site: event?.site ?? '',
    stop: () => {
      if (event) {
        void window.hermesDesktop?.stopPreviewCapture?.(event.webContentsId)
      }
    },
    tabId
  }
}

type PermissionState = ReturnType<typeof usePreviewPermission>

/**
 * One Browser tab's camera and microphone question. App UI over the page, like
 * the HTTP sign-in prompt beside it: the agent's tools act inside the
 * `<webview>` and can neither see nor press it. It never takes the keyboard by
 * itself, so a key meant for the page cannot answer it either.
 */
export function PreviewPermission({ answer, request }: Pick<PermissionState, 'answer' | 'request'>) {
  return request ? <PermissionCard answer={answer} key={request.id} request={request} /> : null
}

function PermissionCard({
  answer,
  request
}: Pick<PermissionState, 'answer'> & { request: NonNullable<PermissionState['request']> }) {
  const { t } = useI18n()
  const copy = t.preview.web
  const id = useId()
  const [shownAt] = useState(() => performance.now())
  const use = captureUse(request.wants) ?? 'both'

  const allow = () => {
    if (performance.now() - shownAt >= SETTLE_MS) {
      answer(true)
    }
  }

  const onKeyDown = (event: KeyboardEvent) => {
    // Typing here is not a shortcut for the pane or the chat.
    event.stopPropagation()

    if (event.key === 'Escape') {
      event.preventDefault()
      answer(false)
    }
  }

  return (
    <div
      aria-labelledby={`${id}-site ${id}-ask`}
      className="absolute left-2 top-2 z-20 grid w-[calc(100%-1rem)] max-w-sm gap-3 rounded-xl border border-(--stroke-nous) bg-(--ui-chat-bubble-background) p-3 text-[length:var(--conversation-text-font-size)] text-foreground shadow-nous"
      data-slot="preview-permission"
      onKeyDown={onKeyDown}
      role="group"
    >
      <div className="flex items-start gap-2">
        <Codicon className="mt-0.5 shrink-0" name={captureIcon(use)} size="1rem" />
        <div className="min-w-0 flex-1" role="alert">
          <div className="font-mono text-xs break-all" id={`${id}-site`}>
            {request.origin}
          </div>
          <div className="mt-1 font-medium" id={`${id}-ask`}>
            {copy.permissionAsk[use]}
          </div>
          <div className="mt-1 text-xs text-muted-foreground">{copy.permissionLasts}</div>
        </div>
        <Button aria-label={t.common.close} onClick={() => answer(false)} size="icon-xs" type="button" variant="ghost">
          <Codicon name="close" size="0.8125rem" />
        </Button>
      </div>
      <div className="flex justify-end gap-2">
        <Button onClick={() => answer(false)} size="sm" type="button" variant="ghost">
          {copy.permissionBlock}
        </Button>
        <Button onClick={allow} size="sm" type="button">
          {copy.permissionAllow}
        </Button>
      </div>
    </div>
  )
}
