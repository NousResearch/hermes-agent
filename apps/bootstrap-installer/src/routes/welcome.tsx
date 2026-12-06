import { useStore } from '@nanostores/react'
import { Switch } from 'radix-ui'
import { useId } from 'react'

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
  const autostartId = useId()

  return (
    <div className="hermes-fade-in flex h-full flex-col items-center justify-center px-12 py-10">
      {/* Hero — same recipe the desktop's chat/intro.tsx uses */}
      <div className="w-full max-w-lg min-w-0 text-center">
        <Wing className="mb-6" />

        <p className="m-0 text-balance text-center text-base leading-normal tracking-tight text-muted-foreground">
          The agent that grows with you. We&rsquo;ll set things up in the
          background &mdash; takes a few minutes.
        </p>
      </div>

      <HackeryButton
        className="mt-7 border-primary/45 bg-primary/[0.06] hover:border-primary/80 hover:bg-primary/[0.12]"
        label="Install"
        onClick={() => void startInstall()}
      />

      <label
        className="mt-10 flex w-full max-w-[26rem] cursor-pointer select-none items-center justify-between gap-4 rounded-xl border border-foreground/12 bg-foreground/[0.03] px-4 py-3 text-left transition-colors hover:border-foreground/22 hover:bg-foreground/[0.06]"
        htmlFor={autostartId}
      >
        <span className="flex min-w-0 flex-col gap-0.5">
          <span className="text-[13px] font-medium leading-snug text-foreground" id={`${autostartId}-title`}>
            Start Hermes at login
          </span>
          <span className="text-xs leading-snug text-muted-foreground" id={`${autostartId}-desc`}>
            Keeps mobile, messaging, and routines connected.
          </span>
        </span>
        <Switch.Root
          aria-describedby={`${autostartId}-desc`}
          aria-labelledby={`${autostartId}-title`}
          checked={installGatewayService}
          className="peer inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full bg-foreground/15 p-0.5 ring-1 ring-inset ring-foreground/20 transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-primary/60 data-[state=checked]:bg-primary data-[state=checked]:ring-transparent"
          id={autostartId}
          onCheckedChange={checked => $installGatewayService.set(checked === true)}
        >
          <Switch.Thumb className="pointer-events-none block size-4 rounded-full bg-background shadow-xs transition-transform data-[state=unchecked]:translate-x-0 data-[state=checked]:translate-x-4 data-[state=checked]:bg-primary-foreground" />
        </Switch.Root>
      </label>
    </div>
  )
}
