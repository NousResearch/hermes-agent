import { type FormEvent, type RefObject, useEffect, useId, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { Globe } from '@/lib/icons'
import { cn } from '@/lib/utils'

import type { PreviewSignInCredentials, PreviewSignInRequest } from '../../../../electron/preview-guest-sign-in'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'

/** Take the keyboard only from this pane (its address bar, its page) or from
 *  nothing: a page the agent opened must not catch what is typed in the chat. */
function keepFocusOutsidePane(event: Event, pane: HTMLElement) {
  const active = document.activeElement

  if (active && active !== document.body && !pane.closest('aside')?.contains(active)) {
    event.preventDefault()
  }
}

interface OpenSignIn {
  /** Sent: only the address and the cover stay, until the page arrives. */
  answered: boolean
  request: PreviewSignInRequest
  webContentsId: number
}

/** What the page in `webviewRef` asks for. `open.request.address` belongs in the
 *  address field while it is set: that site is asking, not the page on screen. */
export function usePreviewSignIn(webviewRef: RefObject<null | OffscreenGuest>) {
  const visible = usePaneVisible()
  const [open, setOpen] = useState<null | OpenSignIn>(null)

  useEffect(
    () =>
      window.hermesDesktop?.onPreviewSignIn?.(({ request, webContentsId }) => {
        if (!request) {
          setOpen(current => (current?.webContentsId === webContentsId ? null : current))
        } else if (guestId(webviewRef.current) === webContentsId) {
          if (visible) {
            setOpen({ answered: false, request, webContentsId })
          } else {
            void window.hermesDesktop?.answerPreviewSignIn?.(webContentsId, request.id, null)
          }
        }
      }),
    [visible, webviewRef]
  )

  const answer = (credentials: null | PreviewSignInCredentials) => {
    if (open) {
      setOpen(credentials && open.request.address ? { ...open, answered: true } : null)
      void window.hermesDesktop?.answerPreviewSignIn?.(open.webContentsId, open.request.id, credentials)
    }
  }

  return { answer, open }
}

/**
 * The HTTP sign-in prompt of one Browser tab. It covers the page, not the app,
 * so the chat, the tab strip and the address bar stay usable while it waits.
 * It is app UI: the agent's tools act inside the `<webview>` and cannot see or
 * fill it. The typed values live in the form's own fields until they are sent.
 */
export function PreviewSignIn({ answer, open }: ReturnType<typeof usePreviewSignIn>) {
  const { t } = useI18n()
  const copy = t.preview.web
  const fieldId = useId()
  const [pane, setPane] = useState<HTMLElement | null>(null)

  if (!open || (open.answered && !open.request.coversPage)) {
    return null
  }

  const { answered, request } = open

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    answer({ password: String(form.get('password') ?? ''), username: String(form.get('username') ?? '') })
  }

  return (
    <div
      className={cn('absolute inset-0 z-20 [contain:layout]', request.coversPage ? 'bg-background' : 'bg-black/22')}
      data-slot="preview-sign-in"
      ref={setPane}
    >
      {pane && !answered && (
        <Dialog key={request.id} modal={false} onOpenChange={next => !next && answer(null)} open>
          <DialogContent
            className="max-h-[calc(100%-2rem)] w-[calc(100%-2rem)] max-w-sm"
            container={pane}
            onInteractOutside={event => event.preventDefault()}
            onKeyDown={event => event.stopPropagation()}
            onOpenAutoFocus={event => keepFocusOutsidePane(event, pane)}
            showCloseButton={false}
          >
            <form className="grid gap-4" onSubmit={submit}>
              <DialogHeader>
                <DialogTitle icon={Globe}>{copy.siteSignInTitle}</DialogTitle>
                <div className="font-mono text-xs break-all text-foreground">{request.origin}</div>
                <DialogDescription>{copy.siteSignInBody}</DialogDescription>
              </DialogHeader>
              <Field htmlFor={`${fieldId}-user`} label={copy.siteSignInUser}>
                <Input id={`${fieldId}-user`} name="username" />
              </Field>
              <Field htmlFor={`${fieldId}-password`} label={copy.siteSignInPassword}>
                <Input id={`${fieldId}-password`} name="password" type="password" />
                {request.retry && <FieldHint error>{copy.siteSignInRetry}</FieldHint>}
              </Field>
              <DialogFooter>
                <Button onClick={() => answer(null)} type="button" variant="ghost">
                  {t.common.cancel}
                </Button>
                <Button type="submit">{copy.siteSignInSubmit}</Button>
              </DialogFooter>
            </form>
          </DialogContent>
        </Dialog>
      )}
    </div>
  )
}
