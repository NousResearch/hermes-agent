import { type FormEvent, type RefObject, useEffect, useId, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { Globe } from '@/lib/icons'

import type { PreviewSignInCredentials, PreviewSignInEvent } from '../../../../electron/preview-guest-sign-in'

import type { OffscreenGuest } from './preview-guest-offscreen'
import { type GuestPromptBridge, useGuestPrompt } from './preview-guest-prompt'
import { focusOnOpen, PageQuestion } from './preview-page-question'

/** `answered`: sent; only the address and the cover stay, until the page arrives. */
type SignInEvent = PreviewSignInEvent & { answered?: boolean }

const bridge: GuestPromptBridge<SignInEvent> = {
  refuse: (webContentsId, id) => void window.hermesDesktop?.answerPreviewSignIn?.(webContentsId, id, 'unseen'),
  subscribe: callback => window.hermesDesktop?.onPreviewSignIn?.(callback)
}

/** What the page in `webviewRef` asks for. `open.request.address` belongs in the
 *  address field while it is set: that site is asking, not the page on screen. */
export function usePreviewSignIn(webviewRef: RefObject<null | OffscreenGuest>) {
  const [event, setEvent] = useGuestPrompt(webviewRef, bridge)
  const open = event?.request ? { ...event, request: event.request } : null

  const answer = (credentials: null | PreviewSignInCredentials) => {
    if (open) {
      setEvent(credentials && open.request.address ? { ...open, answered: true } : null)
      void window.hermesDesktop?.answerPreviewSignIn?.(open.webContentsId, open.request.id, credentials)
    }
  }

  return { answer, open }
}

/** The HTTP sign-in prompt of one Browser tab. The typed values live in the
 *  form's own fields until they are sent, also while it `waits` for another
 *  question to be answered first. */
export function PreviewSignIn({
  answer,
  open,
  waits = false
}: ReturnType<typeof usePreviewSignIn> & { waits?: boolean }) {
  const { t } = useI18n()
  const copy = t.preview.web
  const fieldId = useId()
  const form = useRef<HTMLFormElement | null>(null)
  const id = open?.request.id

  useEffect(() => {
    if (!waits) {
      focusOnOpen(form.current)
    }
  }, [id, waits])

  if (!open || (open.answered && !open.request.coversPage)) {
    return null
  }

  const { answered, request } = open

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const typed = new FormData(event.currentTarget)
    answer({ password: String(typed.get('password') ?? ''), username: String(typed.get('username') ?? '') })
  }

  return (
    <PageQuestion covers={request.coversPage} onCancel={() => answer(null)} slot="preview-sign-in" waits={waits}>
      {!answered && (
        <form
          aria-describedby={`${fieldId}-body`}
          aria-labelledby={`${fieldId}-title`}
          className="grid gap-4"
          key={request.id}
          onSubmit={submit}
          ref={form}
        >
          <DialogHeader>
            <DialogTitle icon={Globe} id={`${fieldId}-title`}>
              {request.certificate ? copy.certificateTitle : copy.siteSignInTitle}
            </DialogTitle>
            <div className="font-mono text-xs break-all text-foreground">{request.origin}</div>
            {request.popup && <div className="text-xs">{copy.siteSignInPopup}</div>}
            <DialogDescription id={`${fieldId}-body`}>
              {request.certificate ? copy.certificateLocalBody : copy.siteSignInBody}
            </DialogDescription>
          </DialogHeader>
          {!request.certificate && (
            <>
              <Field htmlFor={`${fieldId}-user`} label={copy.siteSignInUser}>
                <Input id={`${fieldId}-user`} name="username" />
              </Field>
              <Field htmlFor={`${fieldId}-password`} label={copy.siteSignInPassword}>
                <Input id={`${fieldId}-password`} name="password" type="password" />
                {request.retry && <FieldHint error>{copy.siteSignInRetry}</FieldHint>}
              </Field>
            </>
          )}
          <DialogFooter>
            <Button onClick={() => answer(null)} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button type="submit">{request.certificate ? copy.certificateOpenAnyway : copy.siteSignInSubmit}</Button>
          </DialogFooter>
        </form>
      )}
    </PageQuestion>
  )
}
