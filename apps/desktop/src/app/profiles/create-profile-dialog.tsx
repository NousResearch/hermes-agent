import { PROFILE_ID_ARG_RE } from '@hermes/shared/profile-id'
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
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import { createProfile, updateProfileSoul } from '@/hermes'
import { useI18n } from '@/i18n'
import { dropBrowserProfilePrefs } from '@/lib/browser-profile-prefs'
import { errorPageText } from '@/lib/error-page-text'
import { AlertTriangle } from '@/lib/icons'
import { slug } from '@/lib/sanitize'
import { shellCopy } from '@/lib/shell-copy'
import type { ProfileInfo } from '@/types/hermes'

export function isValidProfileName(name: string): boolean {
  return PROFILE_ID_ARG_RE.test(name.trim())
}

// Self-contained create flow (name + clone toggle + optional SOUL.md). Owns the
// createProfile/updateProfileSoul calls so every caller just refreshes/selects
// via onCreated. SOUL left blank keeps the cloned/blank persona untouched.
export function CreateProfileDialog({
  onClose,
  onCreated,
  open,
  profiles = [],
  scope,
  initialCloneFrom = 'default',
  title
}: {
  onClose: () => void
  onCreated?: (name: string) => Promise<void> | void
  open: boolean
  profiles?: ProfileInfo[]
  scope?: ProfileScope
  initialCloneFrom?: string | null
  /** The verb that opened it ("Duplicate agent"); the default is New agent. */
  title?: string
}) {
  const { t } = useI18n()
  const p = t.profiles
  const [name, setName] = useState('')
  const [cloneFrom, setCloneFrom] = useState<null | string>(initialCloneFrom)
  const [soul, setSoul] = useState('')
  const [status, setStatus] = useState<'done' | 'idle' | 'saving'>('idle')
  const [error, setError] = useState<null | string>(null)

  // The success state shows briefly before the dialog closes; a dialog that unmounts first must not
  // call back into a page that is gone.
  const closing = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(closing.current), [])

  useEffect(() => {
    if (!open) {
      return
    }

    setName('')
    setCloneFrom(initialCloneFrom)
    setSoul('')
    setError(null)
    setStatus('idle')
  }, [open, initialCloneFrom])

  const trimmed = name.trim()
  const invalid = trimmed !== '' && !isValidProfileName(trimmed)
  const busy = status === 'saving' || status === 'done'

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()

    if (!trimmed || invalid) {
      setError(invalid ? p.invalidName(p.nameHint) : p.nameRequired)

      return
    }

    setStatus('saving')
    setError(null)

    try {
      const payload = { name: trimmed, clone_from: cloneFrom, ...(soul.trim() ? { soul } : {}) }
      const result = await (scope === undefined ? createProfile(payload) : createProfile(payload, scope))
      // A create never lands on a live profile's name, so a folder or startup profile stored under
      // it was left by a profile deleted before delete dropped them.
      dropBrowserProfilePrefs(trimmed, scope && typeof scope === 'object' ? scope.connectionId : undefined)

      // Older remote backends do not accept an initial persona in the create request.
      if (soul.trim() && !result.soul_set) {
        await updateProfileSoul(
          trimmed,
          soul,
          scope && typeof scope === 'object' ? { ...scope, profile: trimmed } : trimmed
        )
      }

      await onCreated?.(trimmed)
      setStatus('done')
      closing.current = window.setTimeout(onClose, 800)
    } catch (err) {
      setStatus('idle')
      setError(errorPageText(err) ?? (err instanceof Error ? err.message : p.failedCreate))
    }
  }

  return (
    <Dialog onOpenChange={value => !value && !busy && onClose()} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{title ?? p.newProfile}</DialogTitle>
          <DialogDescription>{p.createDesc}</DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" onSubmit={handleSubmit}>
          <Field htmlFor="new-profile-name" label={p.nameLabel}>
            <SanitizedInput
              aria-invalid={invalid}
              autoFocus
              id="new-profile-name"
              onValueChange={setName}
              placeholder={shellCopy({ classic: 'my-profile', redesign: 'my-agent' })}
              sanitize={slug}
              value={name}
            />
            <FieldHint error={invalid}>{p.nameHint}</FieldHint>
          </Field>

          <Field htmlFor="new-profile-clone-from" label={p.cloneFrom}>
            <Select
              onValueChange={value => setCloneFrom(value === '__none__' ? null : value)}
              value={cloneFrom ?? '__none__'}
            >
              <SelectTrigger className="h-9 rounded-md" id="new-profile-clone-from">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="__none__">{p.cloneFromNone}</SelectItem>
                {profiles.map(profile => (
                  <SelectItem key={profile.name} value={profile.name}>
                    {profile.name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <FieldHint>{p.cloneFromDesc}</FieldHint>
          </Field>

          <Field htmlFor="new-profile-soul" label="SOUL.md" optional optionalLabel={p.soulOptional}>
            <Textarea
              className="min-h-28 font-mono text-xs leading-5"
              id="new-profile-soul"
              onChange={event => setSoul(event.target.value)}
              placeholder={p.soulPlaceholder(cloneFrom ? p.soulPlaceholderCloned : p.soulPlaceholderEmpty)}
              value={soul}
            />
          </Field>

          {error && (
            <div className="flex max-h-40 items-start gap-2 overflow-y-auto rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
              <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
              {/* The body is unselectable app-wide; an error is text the user copies into a report. */}
              <span className="min-w-0 select-text wrap-anywhere">{error}</span>
            </div>
          )}

          <DialogFooter>
            <Button disabled={busy} onClick={onClose} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={busy || !trimmed || invalid} type="submit">
              <ActionStatus busy={p.creating} done={p.created} idle={p.createAction} state={status} />
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
