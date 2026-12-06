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
        className="mt-8 border-primary bg-primary px-8 py-3 text-primary-foreground shadow-[0_6px_24px_color-mix(in_srgb,var(--theme-primary)_22%,transparent)] hover:border-primary hover:bg-primary/90 [&>span:first-child]:text-primary-foreground/55 [&>span:last-child]:text-primary-foreground/55 [&>span:first-child]:group-hover:text-primary-foreground [&>span:last-child]:group-hover:text-primary-foreground"
        label="Install"
        onClick={() => void startInstall()}
      />

      <label
        className="mt-9 flex w-full max-w-[26rem] cursor-pointer select-none items-center justify-between gap-4 rounded-xl border border-foreground/10 bg-foreground/[0.025] px-4 py-3 text-left transition-colors hover:border-foreground/20 hover:bg-foreground/[0.05]"
        htmlFor={autostartId}
      >
        <span className="flex min-w-0 flex-col gap-0.5">
          <span
            className="flex items-center gap-2 text-[13px] font-medium leading-snug text-foreground"
            id={`${autostartId}-title`}
          >
            <span
              aria-hidden
              className={
                installGatewayService
                  ? 'size-1.5 shrink-0 rounded-full bg-emerald-500 transition-colors dark:bg-emerald-400 dark:shadow-[0_0_8px_rgba(52,211,153,0.55)]'
                  : 'size-1.5 shrink-0 rounded-full bg-foreground/25 transition-colors'
              }
            />
            <span>Start Hermes at login</span>
          </span>
          <span className="text-xs leading-snug text-muted-foreground" id={`${autostartId}-desc`}>
            {installGatewayService
              ? 'Keeps mobile, messaging, and routines connected.'
              : 'Only stays connected while Hermes is open.'}
          </span>
        </span>
        <Switch.Root
          aria-describedby={`${autostartId}-desc`}
          aria-labelledby={`${autostartId}-title`}
          checked={installGatewayService}
          className="peer inline-flex h-[18px] w-8 shrink-0 cursor-pointer items-center rounded-full bg-foreground/15 p-0.5 ring-1 ring-inset ring-foreground/20 transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-primary/60 data-[state=checked]:bg-primary/85 data-[state=checked]:ring-transparent"
          id={autostartId}
          onCheckedChange={checked => $installGatewayService.set(checked === true)}
        >
          <Switch.Thumb className="pointer-events-none block size-3.5 rounded-full bg-background shadow-xs transition-transform data-[state=unchecked]:translate-x-0 data-[state=checked]:translate-x-3.5 data-[state=checked]:bg-primary-foreground" />
        </Switch.Root>
      </label>
    </div>
  )
}
