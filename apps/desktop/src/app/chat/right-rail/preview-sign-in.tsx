import { type FormEvent, type RefObject, useEffect, useId, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import { DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { Globe } from '@/lib/icons'

import type { PreviewSignInCredentials, PreviewSignInRequest } from '../../../../electron/preview-guest-sign-in'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'
import { focusOnOpen, PageQuestion } from './preview-page-question'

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
            void window.hermesDesktop?.answerPreviewSignIn?.(webContentsId, request.id, 'unseen')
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

/** The HTTP sign-in prompt of one Browser tab. The typed values live in the
 *  form's own fields until they are sent. */
export function PreviewSignIn({ answer, open }: ReturnType<typeof usePreviewSignIn>) {
  const { t } = useI18n()
  const copy = t.preview.web
  const fieldId = useId()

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
    <PageQuestion covers={request.coversPage} onCancel={() => answer(null)} slot="preview-sign-in">
      {!answered && (
        <form
          aria-describedby={`${fieldId}-body`}
          aria-labelledby={`${fieldId}-title`}
          className="grid gap-4"
          key={request.id}
          onSubmit={submit}
          ref={focusOnOpen}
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
