import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useEffect, useRef, useState } from 'react'

import { $apiRequestScope, type ProfileScope } from '@/api/client'
import { ActionStatus } from '@/components/ui/action-status'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { SanitizedInput } from '@/components/ui/sanitized-input'
import { renameProfile } from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'
import { migrateMarketSkips } from '@/lib/market-skip-prefs'
import { slug } from '@/lib/sanitize'
import { announceAgentChange } from '@/store/agent-change'
import { migrateAgentSidebarPreferences } from '@/store/agent-sidebar-preferences'
import { moveRecentPages, recentPagesOwner } from '@/store/browser-recents'
import { retireLocalProfileGateways } from '@/store/gateway'
import { renameGoneDrafts } from '@/store/gone-drafts'
import { readableError } from '@/store/notifications'
import { rekeyPortalAgentProjects } from '@/store/portal-projects'
import { renameProfileInRailPrefs } from '@/store/profile'
import { migrateRemoteAgentTabs, migrateTilesForProfile } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

import { isValidProfileName } from './create-profile-dialog'
import type { ProfileOwnerRoute } from './delete-profile-dialog'

// Display names are free text (Unicode fine) — no slug sanitizing.
const identity = (raw: string) => raw

/** Update renderer tile/sidebar/Portal caches after a non-default profile rename succeeds. */
async function migrateRenamedProfileState(
  currentName: string,
  nextName: string,
  connectionId: string
): Promise<void> {
  moveRecentPages(recentPagesOwner(currentName, connectionId), recentPagesOwner(nextName, connectionId))
  announceAgentChange(connectionId, currentName, nextName)
  renameGoneDrafts({ connectionId, from: currentName, to: nextName })

  if (connectionId === LOCAL_CONNECTION_ID) {
    renameProfileInRailPrefs(currentName, nextName)
    await migrateTilesForProfile(currentName, nextName)

    return
  }

  const from = { connectionId, profile: currentName }
  migrateMarketSkips(currentName, nextName, connectionId)
  migrateAgentSidebarPreferences(from, nextName)
  rekeyPortalAgentProjects(from, { connectionId, profile: nextName })
  migrateRemoteAgentTabs({ connectionId, from: currentName, to: nextName })
}

/** The machine a rename runs on: the one named, else the one this window's requests go to. */
function renameMachine(target: ProfileOwnerRoute | ProfileScope | undefined): string {
  const named = target && typeof target === 'object' ? target.connectionId?.trim() : ''

  return named || $apiRequestScope.get().connectionId?.trim() || LOCAL_CONNECTION_ID
}

/** A refused rename in one plain sentence; the backend's own text for a taken name lists terminal commands. */
function refusalText(error: unknown, fallback: string, nameTaken: string): string {
  const { detail, message } = readableError(error, fallback)

  if (/already exists/i.test(detail ?? message)) {
    return nameTaken
  }

  return message === fallback && detail ? detail : message
}

/** Who the rename belongs to, as for DeleteProfileDialog: `scope` from the fleet rail, `owner` from an agent page,
 *  neither for this window's own machine. What moves with it depends only on the machine (renameMachine). */
type RenameProfileOwnership = { owner: ProfileOwnerRoute; scope?: never } | { owner?: never; scope?: ProfileScope }

// Self-contained rename (owns the renameProfile call) so every caller just
// reacts via onRenamed. Unchanged name is a no-op close.
export function RenameProfileDialog({
  currentName,
  displayName,
  isDefault = false,
  onClose,
  onRenamed,
  open,
  owner,
  scope
}: {
  currentName: string
  /** The default agent's display name, else its id: the value this dialog rewrites. Never its bot
   *  title, which masks the display name wherever it is set. */
  displayName?: string
  /** Default profile: sets a presentation-only display name (Unicode ok);
   *  the canonical id stays "default" and no backend teardown is needed. */
  isDefault?: boolean
  onClose: () => void
  onRenamed?: (name: string) => Promise<void> | void
  open: boolean
} & RenameProfileOwnership) {
  const { t } = useI18n()
  const p = t.profiles
  const redesign = usePortalShell()
  const input = useRef<HTMLInputElement>(null)
  // The success state shows briefly before the dialog closes; a dialog that unmounts first must not
  // call back into a page that is gone.
  const closing = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(closing.current), [])

  // The redesign edits the name in place: the field opens holding the name you see, selected, so
  // typing replaces it. Classic starts the default agent's display name blank.
  const initial = isDefault && !redesign ? '' : isDefault ? displayName || currentName : currentName
  const [name, setName] = useState(initial)
  const [status, setStatus] = useState<'done' | 'idle' | 'saving'>('idle')
  const [error, setError] = useState<null | string>(null)

  useEffect(() => {
    if (!open) {
      return
    }

    setName(initial)
    setError(null)
    setStatus('idle')

    if (redesign) {
      const frame = requestAnimationFrame(() => input.current?.select())

      return () => cancelAnimationFrame(frame)
    }
  }, [initial, open, redesign])

  const trimmed = name.trim()
  const unchanged = (!isDefault || redesign) && trimmed === initial
  const invalid = trimmed !== '' && !unchanged && !isDefault && !isValidProfileName(trimmed)
  const busy = status === 'saving' || status === 'done'

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()

    if (unchanged) {
      onClose()

      return
    }

    if (!trimmed || invalid) {
      setError(invalid ? p.invalidName(p.nameHint) : p.nameRequired)

      return
    }

    setStatus('saving')
    setError(null)
    const target = owner ?? scope
    // Read before the request: a machine picked meanwhile is not the one the rename went to.
    const machine = renameMachine(target)

    try {
      // A retained renderer socket for the old name would treat the rename's
      // backend teardown as a transient drop and redial, resurrecting the
      // old-name backend whose ensure_hermes_home() recreates the directory
      // the rename just moved (same class as the delete path, #88638).
      if (!isDefault && machine === LOCAL_CONNECTION_ID) {
        retireLocalProfileGateways(currentName)
      }

      await (target == null ? renameProfile(currentName, trimmed) : renameProfile(currentName, trimmed, target))

      // The sessions moved with the directory; the tabs, cached tails and
      // remembered ids keyed by the old name must follow, or every open
      // dials a backend that no longer exists (#111868).
      if (!isDefault) {
        await migrateRenamedProfileState(currentName, trimmed, machine)
      }

      await onRenamed?.(trimmed)
      setStatus('done')
      closing.current = window.setTimeout(onClose, 800)
    } catch (err) {
      setStatus('idle')
      setError(refusalText(err, p.failedRename, t.connectorsPage.add.nameTaken))
    }
  }

  return (
    <Dialog onOpenChange={value => !value && !busy && onClose()} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{isDefault ? p.displayNameTitle : p.renameTitle}</DialogTitle>
          <DialogDescription>
            {isDefault ? (
              p.displayNameDesc
            ) : (
              <>
                {p.renameDescPrefix}
                <span className="font-mono">~/.local/bin</span>
                {p.renameDescSuffix}
              </>
            )}
          </DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" onSubmit={handleSubmit}>
          <Field htmlFor="rename-profile-name" label={isDefault ? p.displayNameLabel : p.newNameLabel}>
            <SanitizedInput
              aria-invalid={invalid}
              autoFocus
              id="rename-profile-name"
              onValueChange={setName}
              ref={input}
              sanitize={isDefault ? identity : slug}
              value={name}
            />
            {!isDefault && <FieldHint error={invalid}>{p.nameHint}</FieldHint>}
          </Field>

          {error && (
            <div className="flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
              <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <DialogFooter>
            <Button disabled={busy} onClick={onClose} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={busy || invalid || unchanged} type="submit">
              <ActionStatus busy={p.renaming} done={p.renamed} idle={p.rename} state={status} />
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
