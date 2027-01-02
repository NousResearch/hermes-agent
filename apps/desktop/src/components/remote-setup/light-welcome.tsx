import './light-welcome.css'

import { useId, useState } from 'react'
import { createPortal } from 'react-dom'

import { TermsNotice } from '@/app/shell/terms-butterbar'
import { LocalAgentWelcome, LocalAgentWelcomeButton } from '@/components/local-agent/local-agent-welcome'
import { useLocalAgentOffered } from '@/components/local-agent/use-local-agent'
import { Button } from '@/components/ui/button'
import { DialogPortalContainerContext } from '@/components/ui/dialog-portal-context'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Cloud, Link } from '@/lib/icons'

import { FirstRunRemoteSetup } from './first-run'
import { PortalProgress } from './light-portal-connect'
import { lightSetupCopy } from './light-setup-copy'
import { usePortalSetup } from './use-portal-setup'

export function LightWelcome() {
  const { locale, t } = useI18n()
  const copy = lightSetupCopy(locale)
  const portal = usePortalSetup({ addAll: true })
  const [remote, setRemote] = useState(false)
  const [local, setLocal] = useState(false)
  const localOffered = useLocalAgentOffered()
  const [stage, setStage] = useState<HTMLDivElement | null>(null)
  const otherLabel = useId()
  const choosing = portal.team || portal.phase !== 'idle'
  const addingLocal = local && localOffered && !choosing

  if (remote) {
    return <FirstRunRemoteSetup lightWelcome onBack={() => setRemote(false)} />
  }

  // Keep the setup stage and its portaled account menu together above the modal shield.
  return createPortal(
    <div
      className="light-setup fixed inset-0 z-(--z-setup) flex overflow-y-auto bg-background p-4"
      data-modal-inert=""
      ref={setStage}
    >
      <DialogPortalContainerContext.Provider value={stage}>
        <div
          className="m-auto grid w-full min-w-0 grid-cols-1 gap-6 pt-6"
          data-step={choosing ? (portal.team?.agents.length ? 'picker' : 'account') : 'welcome'}
        >
          {!choosing && (
            <header className="text-center">
              <h2 className="light-setup-title">{copy.welcome}</h2>
              {!addingLocal && <p className="mt-2 text-sm text-muted-foreground">{copy.intro}</p>}
            </header>
          )}
          <div className="light-setup-card grid min-w-0 grid-cols-1 gap-5 rounded-2xl bg-card p-5 shadow-nous sm:p-8">
            {choosing ? (
              <PortalProgress firstRun portal={portal} />
            ) : addingLocal ? (
              <LocalAgentWelcome onBack={() => setLocal(false)} />
            ) : (
              <>
                <Button onClick={() => void portal.discover()} size="touch">
                  <Cloud className="size-5" />
                  {t.install.signInWith('Nous Portal')}
                </Button>
                {portal.loginFailed && (
                  <Button onClick={() => void portal.discover('another')} size="touch" variant="secondary">
                    {t.install.changeCloudAccount}
                  </Button>
                )}
                <div
                  aria-labelledby={otherLabel}
                  className="grid gap-3 border-t border-(--ui-stroke-tertiary) pt-5"
                  role="group"
                >
                  <p className="text-sm text-muted-foreground" id={otherLabel}>
                    {copy.other}
                  </p>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <Tip label={copy.remoteHelp}>
                      <Button
                        className="gap-2 whitespace-normal"
                        onClick={() => setRemote(true)}
                        size="touch"
                        variant="secondary"
                      >
                        <Link className="size-4" />
                        {copy.selfHosted}
                      </Button>
                    </Tip>
                    <LocalAgentWelcomeButton
                      offered={localOffered}
                      onChoose={() => setLocal(true)}
                      onDownload={() => void portal.open('https://hermesagent.com/desktop')}
                    />
                  </div>
                </div>
              </>
            )}
            {portal.error && (
              <p className="text-sm text-destructive" role="alert">
                {portal.error}
              </p>
            )}
          </div>
          <footer className="grid gap-1 text-center text-xs text-muted-foreground [&_a]:underline">
            {!addingLocal && <p>{t.install.remoteAccessOff}</p>}
            {!choosing && (
              <p>
                <TermsNotice />
              </p>
            )}
          </footer>
        </div>
      </DialogPortalContainerContext.Provider>
    </div>,
    document.body
  )
}
