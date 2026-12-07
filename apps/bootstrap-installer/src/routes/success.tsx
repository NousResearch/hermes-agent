import { useStore } from '@nanostores/react'
import { AlertCircle } from 'lucide-react'
import { useState } from 'react'

import { HackeryButton } from '../components/hackery-button'
import { Wing } from '../components/wing'
import { LaunchStillOpenError } from '../lib/launch'
import { $gatewayServiceOutcome, launchHermesDesktop } from '../store'

interface LaunchFailure {
  title: string
  message: string
}

/*
 * Success screen. The brand wing stays as the visual anchor (as on Welcome
 * and the desktop chat intro), with the status as the heading below it.
 *
 * Launching the desktop can fail (e.g. Stage-Desktop was skipped and
 * Hermes.exe doesn't exist). We catch the Tauri error and surface it
 * inline rather than silently doing nothing — the previous version
 * had `onClick={() => void launchHermesDesktop()}` which swallowed
 * the rejection and left the user staring at an unresponsive button.
 */
export default function Success() {
  const gatewayService = useStore($gatewayServiceOutcome)
  const [error, setError] = useState<LaunchFailure | null>(null)
  const [launching, setLaunching] = useState(false)

  async function handleLaunch() {
    setError(null)
    setLaunching(true)

    try {
      await launchHermesDesktop()
      // On success the installer exits and control never returns here; a
      // launch whose exit stalls rejects with LaunchStillOpenError instead.
    } catch (e) {
      const title =
        e instanceof LaunchStillOpenError ? 'Setup is still open' : 'Couldn’t launch the desktop app'

      setError({ title, message: e instanceof Error ? e.message : String(e) })
      setLaunching(false)
    }
  }

  return (
    <div className="hermes-fade-in flex h-full flex-col items-center justify-center gap-8 px-12 py-10">
      <div className="w-full max-w-2xl min-w-0 text-center">
        <Wing className="mb-6" />

        <h1 className="mb-2 text-xl font-semibold tracking-tight text-foreground">Hermes is ready</h1>

        <p className="m-0 text-center text-base leading-normal tracking-tight text-muted-foreground">
          You can launch from here, or any time from your terminal with{' '}
          <code className="font-mono text-sm text-foreground/80">hermes desktop</code>.
        </p>
      </div>

      <HackeryButton
        className="border-primary bg-primary px-8 py-3 text-primary-foreground shadow-[0_6px_24px_color-mix(in_srgb,var(--theme-primary)_22%,transparent)] hover:border-primary hover:bg-primary/90 [&>span:first-child]:text-primary-foreground/55 [&>span:last-child]:text-primary-foreground/55 [&>span:first-child]:group-hover:text-primary-foreground [&>span:last-child]:group-hover:text-primary-foreground"
        disabled={launching}
        label={launching ? 'Launching' : 'Launch'}
        loading={launching}
        onClick={() => void handleLaunch()}
      />

      {gatewayService === 'installed' && !error && (
        <p className="m-0 font-mono text-xs text-muted-foreground">
          Starts at login &middot; mobile, messaging, and routines stay connected
        </p>
      )}

      {gatewayService === 'failed' && !error && (
        <p className="m-0 font-mono text-xs text-muted-foreground">
          Couldn&apos;t enable login startup automatically &middot; you can turn it on in Settings
        </p>
      )}

      {error && (
        <div className="flex max-w-2xl items-start gap-2 text-sm" role="alert">
          <AlertCircle className="mt-0.5 shrink-0 text-destructive" size={16} />
          <div className="min-w-0">
            <div className="font-medium text-destructive">{error.title}</div>
            <div className="mt-0.5 text-muted-foreground">{error.message}</div>
          </div>
        </div>
      )}
    </div>
  )
}
