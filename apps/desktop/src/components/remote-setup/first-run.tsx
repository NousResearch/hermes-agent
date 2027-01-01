import { useState } from 'react'
import type { ReactElement } from 'react'
import { createPortal } from 'react-dom'

import { BrandMark } from '@/components/brand-mark'
import { Button } from '@/components/ui/button'
import { DialogPortalContainerContext } from '@/components/ui/dialog-portal-context'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { isMainWindow, reloadWithoutLaunchRoute } from '@/store/windows'

import { RemoteSetupFields } from './fields'
import { LightPortalConnect } from './light-portal-connect'
import { lightSetupCopy } from './light-setup-copy'
import { useRemoteSetup } from './use-remote-setup'

interface FirstRunRemoteSetupProps {
  allowPortal?: boolean
  lightWelcome?: boolean
  onBack: () => void
}

// Near the centre while the form is empty, but fixed from the top: a centred card would move the address
// field each time a row below it comes or goes (#173947).
const CARD_POSITION = 'mx-auto mt-[max(0px,calc(50dvh-10.25rem))] mb-auto'

// Electron reconnects only the main window after an apply; any other still names its old gateway.
const finishFor = (close: () => void) => (isMainWindow() ? close : reloadWithoutLaunchRoute)

export function FirstRunRemoteSetup({ allowPortal, lightWelcome, onBack }: FirstRunRemoteSetupProps): ReactElement {
  const { locale, t } = useI18n()
  const copy = t.install
  const setup = useRemoteSetup({ host: 'first-run' })
  const [applying, setApplying] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [stage, setStage] = useState<HTMLDivElement | null>(null)

  const finish = finishFor(onBack)

  const apply = async (): Promise<void> => {
    if (!setup.canCommit || applying) {
      return
    }

    setApplying(true)
    setError(null)

    try {
      await window.hermesDesktop.applyConnectionConfig(setup.payload)
      finish()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err || t.settings.gateway.applyFailed))
    } finally {
      setApplying(false)
    }
  }

  const light = lightWelcome ? lightSetupCopy(locale) : null
  const size = light ? 'lg' : 'sm'
  const fields = (
    <>
      <div>
        <RemoteSetupFields disabled={applying} setup={setup} welcomeUrlLabel={light?.gateway} />
        {error ? <div className="mt-3 text-sm text-destructive">{error}</div> : null}
      </div>
      <div
        className={
          light
            ? 'mt-4 flex flex-wrap items-center justify-end gap-2'
            : 'mt-7 flex flex-wrap items-center justify-between gap-3'
        }
      >
        <Button disabled={applying} onClick={onBack} size={size} variant="ghost">
          {light ? t.common.back : copy.backToSetup}
        </Button>
        <div className="flex flex-wrap items-center justify-end gap-2">
          {(!light || (setup.credentials.url && !setup.canCommit)) && (
            <Button
              disabled={setup.testing || applying || !setup.canTest}
              onClick={() => void setup.test()}
              size={size}
              variant="secondary"
            >
              {setup.testing ? <Loader2 className="animate-spin" /> : null}
              {copy.testConnection}
            </Button>
          )}
          <Button disabled={applying || !setup.canCommit} onClick={() => void apply()} size={size}>
            {applying ? <Loader2 className="animate-spin" /> : null}
            {light ? t.common.connect : copy.applyRemote}
          </Button>
        </div>
      </div>
    </>
  )

  if (light) {
    return (
      <div className="light-setup light-setup-remote fixed inset-0 z-(--z-setup) flex overflow-y-auto bg-background/90 p-4">
        <div className={`light-setup-card ${CARD_POSITION} min-w-0 rounded-2xl bg-card p-5 shadow-nous`}>
          <header className="mb-10">
            <h2 className="light-setup-title">{light.remoteTitle}</h2>
            <p className="mt-1 text-sm text-muted-foreground">{light.remoteHelp}</p>
          </header>
          {fields}
        </div>
      </div>
    )
  }

  // Keep the setup stage and its portaled account menu together above the modal shield.
  return createPortal(
    <div
      className="fixed inset-0 z-(--z-setup) flex overflow-y-auto bg-background/90 p-4 backdrop-blur-md"
      data-modal-inert=""
      ref={setStage}
    >
      <div
        className={`${CARD_POSITION} w-full max-w-xl rounded-xl border border-(--stroke-nous) bg-card p-8 shadow-nous`}
      >
        <div className="flex items-start gap-4">
          <BrandMark className="size-11 shrink-0" />
          <div className="min-w-0">
            <h2 className="text-xl font-semibold tracking-tight">{copy.remoteSetupTitle}</h2>
            <p className="mt-1.5 text-sm text-muted-foreground">{copy.remoteSetupDesc}</p>
          </div>
        </div>
        <div className="mt-6">
          {allowPortal && window.hermesDesktop?.remoteOnlyBackend ? (
            <DialogPortalContainerContext.Provider value={stage}>
              <LightPortalConnect disabled={applying || setup.testing || setup.signingIn} onApplied={finish}>
                {fields}
              </LightPortalConnect>
            </DialogPortalContainerContext.Provider>
          ) : (
            fields
          )}
        </div>
      </div>
    </div>,
    document.body
  )
}
