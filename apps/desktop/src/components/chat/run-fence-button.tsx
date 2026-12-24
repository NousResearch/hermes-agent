import { useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { Codicon } from '@/components/ui/codicon'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

/** Hover control on a chat shell fence: confirm, then run the fence in a new terminal tab, in the
 *  folder and on the machine of the chat it is rendered in (a split tile's own, not the main chat's). Nothing
 *  runs from the click alone; the dialog shows the exact text that goes to the shell. */
export function RunFenceButton({ className, code }: { className?: string; code: string }) {
  const { t } = useI18n()
  const copy = t.assistant.tool
  const view = useSessionView()
  const { connectionId, profile, profileOnly } = useComposerScope()
  const [open, setOpen] = useState(false)
  const command = code.trim()

  return (
    <>
      <Tip label={copy.runInTerminal}>
        <button
          aria-label={copy.runInTerminal}
          className={cn(
            'inline-flex items-center rounded-sm px-1.5 py-0.5 text-[0.75rem] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground',
            className
          )}
          onClick={() => setOpen(true)}
          type="button"
        >
          <Codicon className="leading-none" name="play" size="0.75rem" />
        </button>
      </Tip>
      {open && (
        <ConfirmDialog
          confirmLabel={copy.runInTerminalConfirm}
          description={copy.runInTerminalBody}
          dismissOnConfirm
          onClose={() => setOpen(false)}
          onConfirm={async () => {
            // `profileOnly`: that connection is only the primary shown for the profile, not a known owner.
            const chat = { connectionId: profileOnly ? null : connectionId, cwd: view.$cwd.get(), profile }
            // Loaded on use: the terminal store stays out of the chat's code-fence chunk.
            const { runInNewTerminal } = await import('@/app/right-sidebar/terminal/run-in-terminal')

            if (!runInNewTerminal(command, chat)) {
              throw new Error(copy.runInTerminalUnavailable)
            }
          }}
          open
          safeDefault
          title={copy.runInTerminal}
        >
          <pre className="max-h-[40vh] overflow-auto whitespace-pre-wrap break-all rounded-md bg-(--ui-bg-editor) px-3 py-2 font-mono text-xs text-foreground/90">
            {command}
          </pre>
        </ConfirmDialog>
      )}
    </>
  )
}
