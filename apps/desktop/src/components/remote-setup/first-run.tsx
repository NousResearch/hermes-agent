import { useState } from 'react'
import type { ReactElement } from 'react'

import { BrandMark } from '@/components/brand-mark'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'

import { RemoteSetupFields } from './fields'
import { LightPortalConnect } from './light-welcome'
import { useRemoteSetup } from './use-remote-setup'

interface FirstRunRemoteSetupProps {
  allowPortal?: boolean
  onBack: () => void
}

export function FirstRunRemoteSetup({ allowPortal, onBack }: FirstRunRemoteSetupProps): ReactElement {
  const { t } = useI18n()
  const copy = t.install
  const setup = useRemoteSetup({ host: 'first-run' })
  const [applying, setApplying] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const apply = async (): Promise<void> => {
    if (!setup.canCommit || applying) {
      return
    }

    setApplying(true)
    setError(null)

    try {
      await window.hermesDesktop.applyConnectionConfig(setup.payload)
      onBack()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err || t.settings.gateway.applyFailed))
    } finally {
      setApplying(false)
    }
  }

  const fields = (
    <>
      <div>
        <RemoteSetupFields disabled={applying} setup={setup} />
        {error ? <div className="mt-3 text-sm text-destructive">{error}</div> : null}
      </div>
      <div className="mt-7 flex flex-wrap items-center justify-between gap-3">
        <Button disabled={applying} onClick={onBack} size="sm" variant="ghost">
          {copy.backToSetup}
        </Button>
        <div className="flex items-center gap-2">
          <Button
            disabled={setup.testing || applying || !setup.canTest}
            onClick={() => void setup.test()}
            size="sm"
            variant="secondary"
          >
            {setup.testing ? <Loader2 className="animate-spin" /> : null}
            {copy.testConnection}
          </Button>
          <Button disabled={applying || !setup.canCommit} onClick={() => void apply()} size="sm">
            {applying ? <Loader2 className="animate-spin" /> : null}
            {copy.applyRemote}
          </Button>
        </div>
      </div>
    </>
  )

  return (
    <div className="fixed inset-0 z-(--z-setup) flex items-center justify-center bg-background/90 p-4 backdrop-blur-md">
      <div className="flex max-h-full w-full max-w-xl flex-col overflow-auto rounded-xl border border-(--stroke-nous) bg-card p-8 shadow-nous">
        <div className="flex items-start gap-4">
          <BrandMark className="size-11 shrink-0" />
          <div className="min-w-0">
            <h2 className="text-xl font-semibold tracking-tight">{copy.remoteSetupTitle}</h2>
            <p className="mt-1.5 text-sm text-muted-foreground">{copy.remoteSetupDesc}</p>
          </div>
        </div>
        <div className="mt-6">
          {allowPortal && window.hermesDesktop?.remoteOnlyBackend ? (
            <LightPortalConnect disabled={applying || setup.testing || setup.signingIn} onApplied={onBack}>
              {fields}
            </LightPortalConnect>
          ) : fields}
        </div>
      </div>
    </div>
  )
}
