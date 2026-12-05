import { useStore } from '@nanostores/react'

import { HackeryButton } from '../components/hackery-button'
import { Wing } from '../components/wing'
import { $installGatewayService, startInstall } from '../store'

/*
 * Welcome screen.
 *
 * Mirrors the desktop's chat intro (apps/desktop/src/components/chat/intro.tsx):
 * the brand wing in the surface's ink, over one line of copy.
 *
 * No install-path footer. The default install location is correct for
 * 99% of users; the rest will use the CLI installer with a -HermesHome
 * flag. Showing %LOCALAPPDATA% to grandma is developer-brain.
 */
export default function Welcome() {
  const installGatewayService = useStore($installGatewayService)

  return (
    <div className="hermes-fade-in flex h-full flex-col items-center justify-center gap-10 px-12 py-10">
      {/* Hero — same recipe the desktop's chat/intro.tsx uses */}
      <div className="w-full max-w-2xl min-w-0 text-center">
        <Wing className="mb-6" />

        <p className="m-0 text-center text-base leading-normal tracking-tight text-muted-foreground">
          The agent that grows with you. We&rsquo;ll set things up in the
          background &mdash; takes a few minutes.
        </p>
      </div>

      <label className="flex max-w-md cursor-pointer items-start gap-3 text-left">
        <input
          checked={installGatewayService}
          className="mt-0.5 size-4 shrink-0 cursor-pointer accent-current"
          onChange={event => $installGatewayService.set(event.target.checked)}
          type="checkbox"
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-sm font-medium text-foreground">Keep Hermes running in the background</span>
          <span className="text-xs text-muted-foreground">
            Start at login so mobile, messaging, and routines stay connected.
          </span>
        </span>
      </label>

      <HackeryButton label="Install" onClick={() => void startInstall()} />
    </div>
  )
}
