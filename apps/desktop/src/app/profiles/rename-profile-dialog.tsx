import { useEffect, useRef, useState } from 'react'

import type { ProfileScope } from '@/api/client'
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
import { renameProfile, setProfileDisplayName } from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'
import { slug } from '@/lib/sanitize'
import { migrateAgentSidebarPreferences } from '@/store/agent-sidebar-preferences'
import { retireLocalProfileGateways } from '@/store/gateway'
import { rekeyPortalAgentProjects } from '@/store/portal-projects'
import { migrateTilesForProfile } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

import { isValidProfileName } from './create-profile-dialog'
import type { ProfileOwnerRoute } from './delete-profile-dialog'

// Display names are free text (Unicode fine) — no slug sanitizing.
const identity = (raw: string) => raw

/** What a named agent's dialog edits: the label people read, or the id its folder and wrappers use. */
type RenameMode = 'display' | 'id'

/** Update renderer tile/sidebar/Portal caches after a non-default profile rename succeeds. */
async function migrateRenamedProfileState(
  currentName: string,
  nextName: string,
  target: { local: boolean; owner?: ProfileOwnerRoute; scope?: ProfileScope }
): Promise<void> {
  if (target.local) {
    await migrateTilesForProfile(currentName, nextName)

    return
  }

  if (target.owner) {
    const remoteFrom = { connectionId: target.owner.connectionId, profile: currentName }
    migrateAgentSidebarPreferences(remoteFrom, nextName)
    rekeyPortalAgentProjects(remoteFrom, { connectionId: target.owner.connectionId, profile: nextName })

    return
  }

  const scopedConnectionId =
    target.scope && typeof target.scope === 'object' ? target.scope.connectionId?.trim() || null : null

  if (scopedConnectionId && scopedConnectionId !== 'local') {
    rekeyPortalAgentProjects(
      { connectionId: scopedConnectionId, profile: currentName },
      { connectionId: scopedConnectionId, profile: nextName }
    )
  }
}

/** Who the rename belongs to, as for DeleteProfileDialog. `scope` is a profile on a gateway other than
 *  this window's: nothing local is retired or migrated. `owner` is an agent page's resolved route: a
 *  local owner retires and migrates like an unscoped rename, a remote one moves its sidebar state. */
type RenameProfileOwnership = { owner: ProfileOwnerRoute; scope?: never } | { owner?: never; scope?: ProfileScope }

/** The dialog opens on the name the agent shows: its label when it has one apart from its id, else
 *  the id itself. A named agent can always switch to the other mode. */
function openingMode(isDefault: boolean, currentName: string, displayName?: string): RenameMode {
  const label = displayName?.trim()

  return isDefault || (label && label !== currentName) ? 'display' : 'id'
}

/** The redesign edits the name in place: the field opens holding the name you see, selected, so
 *  typing replaces it. Classic starts the default agent's display name blank. */
function openingValue(
  labelMode: boolean,
  { currentName, displayName, isDefault, redesign }: { currentName: string; displayName?: string; isDefault: boolean; redesign: boolean }
): string {
  if (!labelMode) {
    return currentName
  }

  return isDefault && !redesign ? '' : displayName || currentName
}

interface RenameSave {
  currentName: string
  isDefault: boolean
  labelMode: boolean
  local: boolean
  next: string
  owner?: ProfileOwnerRoute
  scope?: ProfileScope
}

/** Write the new name and return the id the agent has afterwards. */
async function saveName({ currentName, isDefault, labelMode, local, next, owner, scope }: RenameSave): Promise<string> {
  const target = owner ?? scope

  if (labelMode && !isDefault) {
    // A label only: the id, its folder and every cache keyed by it stay where they are.
    await (target == null ? setProfileDisplayName(currentName, next) : setProfileDisplayName(currentName, next, target))

    return currentName
  }

  // A retained renderer socket for the old name would treat the rename's
  // backend teardown as a transient drop and redial, resurrecting the
  // old-name backend whose ensure_hermes_home() recreates the directory
  // the rename just moved (same class as the delete path, #88638).
  if (!isDefault && local) {
    retireLocalProfileGateways(currentName)
  }

  await (target == null ? renameProfile(currentName, next) : renameProfile(currentName, next, target))

  // The sessions moved with the directory; the tabs, cached tails and
  // remembered ids keyed by the old name must follow, or every open
  // dials a backend that no longer exists (#111868).
  if (!isDefault) {
    await migrateRenamedProfileState(currentName, next, { local, owner, scope })
  }

  return next
}

function RenameDescription({ isDefault, labelMode }: { isDefault: boolean; labelMode: boolean }) {
  const p = useI18n().t.profiles

  if (isDefault) {
    return <>{p.displayNameDesc}</>
  }

  return labelMode ? (
    <>{p.displayNameNamedDesc}</>
  ) : (
    <>
      {p.renameDescPrefix}
      <span className="font-mono">~/.local/bin</span>
      {p.renameDescSuffix}
    </>
  )
}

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
  /** The name the agent shows (its Bot Mode title or display name), else its id: the value the
   *  display-name mode rewrites. The backend moves a Bot Mode title along with the display name. */
  displayName?: string
  /** Default profile: sets a presentation-only display name (Unicode ok);
   *  the canonical id stays "default" and no backend teardown is needed. */
  isDefault?: boolean
  onClose: () => void
  /** Called with the agent's id after a save: the new id after an id rename, the same id otherwise. */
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

  const startMode = openingMode(isDefault, currentName, displayName)
  const [mode, setMode] = useState<RenameMode>(startMode)
  const labelMode = isDefault || mode === 'display'

  const initial = openingValue(labelMode, { currentName, displayName, isDefault, redesign })
  const [name, setName] = useState(initial)
  const [status, setStatus] = useState<'done' | 'idle' | 'saving'>('idle')
  const [error, setError] = useState<null | string>(null)

  useEffect(() => {
    if (open) {
      setMode(startMode)
    }
  }, [open, startMode])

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
  const invalid = trimmed !== '' && !unchanged && !labelMode && !isValidProfileName(trimmed)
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
    const local = owner ? owner.connectionId === 'local' : scope == null

    try {
      // Not `onRenamed?.(await saveName(...))`: an absent callback would skip evaluating the save.
      const id = await saveName({ currentName, isDefault, labelMode, local, next: trimmed, owner, scope })
      await onRenamed?.(id)
      setStatus('done')
      closing.current = window.setTimeout(onClose, 800)
    } catch (err) {
      setStatus('idle')
      setError(err instanceof Error ? err.message : p.failedRename)
    }
  }

  return (
    <Dialog onOpenChange={value => !value && !busy && onClose()} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{labelMode ? p.displayNameTitle : p.renameTitle}</DialogTitle>
          <DialogDescription>
            <RenameDescription isDefault={isDefault} labelMode={labelMode} />
          </DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" onSubmit={handleSubmit}>
          <Field htmlFor="rename-profile-name" label={labelMode ? p.displayNameLabel : p.newNameLabel}>
            <SanitizedInput
              aria-invalid={invalid}
              autoFocus
              id="rename-profile-name"
              key={mode}
              onValueChange={setName}
              ref={input}
              sanitize={labelMode ? identity : slug}
              value={name}
            />
            {!labelMode && <FieldHint error={invalid}>{p.nameHint}</FieldHint>}
          </Field>

          {!isDefault && (
            <Button
              className="justify-self-start"
              disabled={busy}
              onClick={() => setMode(labelMode ? 'id' : 'display')}
              size="sm"
              type="button"
              variant="link"
            >
              {labelMode ? p.renameIdInstead : p.displayNameInstead}
            </Button>
          )}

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
