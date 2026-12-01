import { useStore } from '@nanostores/react'
import { type KeyboardEvent, useEffect, useId, useRef, useState } from 'react'

import { type HostedArtifactSharingCounts, shareHostedArtifactWithOrg } from '@/api/hosted-artifacts'
import { Button } from '@/components/ui/button'
import { controlVariants } from '@/components/ui/control'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import type { HostedArtifactCopy } from '@/i18n/types_hosted_artifact'
import { writeClipboardText } from '@/lib/clipboard'
import { audienceList } from '@/lib/hosted-artifact-copy'
import { addShareEmails, hostedArtifactShareUrl, parseShareEmails } from '@/lib/hosted-artifacts'
import { X } from '@/lib/icons'
import { cn } from '@/lib/utils'
import {
  $hostedArtifactSharing,
  refreshHostedArtifactSharing,
  setHostedArtifactSharing
} from '@/store/hosted-artifact-sharing'

/** "Only you can see it", or "Shared with everyone in your organisation and 1 person outside it". */
export function sharingLabel(
  copy: HostedArtifactCopy,
  sharing: Pick<HostedArtifactSharingCounts, 'groups' | 'invites' | 'members' | 'org'>
): string {
  const list = audienceList(copy, sharing)

  return list ? copy.sharedWith(list) : copy.sharedWithNobody
}

/**
 * Who can see one hosted artifact (null until read, or when it cannot be). Re-read when the window
 * regains focus: the user may be back from the Portal's share page.
 */
export function useHostedArtifactSharing(id: string | null): HostedArtifactSharingCounts | null {
  const entry = useStore($hostedArtifactSharing)[id ?? '']

  useEffect(() => {
    if (!id || typeof window.hermesDesktop?.api !== 'function') {
      return
    }

    void refreshHostedArtifactSharing(id)

    const onFocus = () => void refreshHostedArtifactSharing(id, { force: true })

    window.addEventListener('focus', onFocus)

    return () => window.removeEventListener('focus', onFocus)
  }, [id])

  return id ? (entry?.sharing ?? null) : null
}

export interface ShareArtifactTarget {
  artifactId: string
  title: string
  viewerUrl: string
}

/** What the agent asked for, filled in when the panel opens; nothing is applied until Save. */
export interface ShareSuggestion {
  org?: boolean
  emails?: readonly string[]
}

function openInBrowser(url: string): void {
  if (window.hermesDesktop?.openExternal) {
    void window.hermesDesktop.openExternal(url)
  } else {
    window.open(url, '_blank', 'noopener,noreferrer')
  }
}

/**
 * Whether Save changes the org switch. Only a switch the user set (or the agent's suggestion they kept)
 * is ever sent: an untouched one is left alone, so a sharing read that failed or hasn't arrived yet can
 * never turn org access off. A page saved just now is private, so there only turning it on counts.
 */
function orgSwitchChanges(
  org: boolean | null,
  target: ShareArtifactTarget | null,
  sharing: HostedArtifactSharingCounts | null
): boolean {
  if (org === null) {
    return false
  }

  return target ? sharing === null || org !== sharing.org : org
}

interface ShareChoice {
  /** Where it is hosted; null while the page is not saved yet. */
  target: ShareArtifactTarget | null
  /** Saves the page first (one not saved yet, or one changed since it was saved) and answers where. */
  saveFirst?: () => Promise<ShareArtifactTarget>
  /** The org switch as shown, and whether Save sends it (`orgSwitchChanges`). */
  org: boolean
  orgChanged: boolean
  emails: string[]
}

/**
 * Apply the panel's choice: save the page first when `saveFirst` is given (so what is shared is what the
 * user sees), apply the org switch here, and open the Portal's share page with any typed people filled in.
 * Answers an error, or null.
 */
async function applyShare(copy: HostedArtifactCopy, choice: ShareChoice): Promise<string | null> {
  const { target, saveFirst, org, orgChanged, emails } = choice
  const where = saveFirst ? await saveFirst() : target

  if (!where) {
    return copy.shareSaveFailed
  }

  if (orgChanged) {
    const result = await shareHostedArtifactWithOrg(where.artifactId, org)

    if (!result.ok) {
      return result.error || copy.shareSaveFailed
    }

    if ('viewer_url' in result) {
      setHostedArtifactSharing(where.artifactId, result)
    }
  }

  if (emails.length > 0) {
    openInBrowser(hostedArtifactShareUrl(where.viewerUrl, emails))
  }

  return null
}

/**
 * The people field: each address becomes a chip on Enter, a comma, a space or leaving the field (a
 * pasted list splits at once), so adding several is plain. What is not an address stays typed, with
 * the panel's error saying so.
 */
function ShareEmailField({
  copy,
  draft,
  emails,
  id,
  onChange
}: {
  copy: HostedArtifactCopy
  draft: string
  emails: readonly string[]
  id: string
  onChange: (emails: string[], draft: string, invalid: string[]) => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)

  // Add the addresses in `text`; `rest` (a half-typed one) stays in the field.
  const add = (text: string, rest = '') => {
    const next = addShareEmails(emails, text)

    onChange(next.emails, [...next.invalid, rest].filter(Boolean).join(' '), next.invalid)
  }

  const onDraftChange = (value: string) => {
    const tail = value.search(/[^\s,;]*$/)

    if (tail === 0) {
      onChange([...emails], value, [])
    } else {
      add(value.slice(0, tail), value.slice(tail))
    }
  }

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'Enter' && draft.trim()) {
      event.preventDefault()
      add(draft)
    } else if (event.key === 'Backspace' && !draft && emails.length > 0) {
      onChange(emails.slice(0, -1), '', [])
    }
  }

  return (
    <div
      className={cn(controlVariants(), 'flex cursor-text flex-wrap items-center gap-1')}
      onClick={() => inputRef.current?.focus()}
    >
      {emails.map(email => (
        <span
          className="inline-flex max-w-full items-center gap-0.5 rounded-full bg-muted py-0.5 pl-2 pr-0.5"
          data-slot="share-artifact-email"
          key={email}
        >
          <span className="truncate">{email}</span>
          <button
            aria-label={copy.shareRemoveEmail(email)}
            className="grid size-4 shrink-0 place-items-center rounded-full text-muted-foreground hover:bg-accent hover:text-foreground"
            onClick={event => {
              event.stopPropagation()
              onChange(
                emails.filter(other => other !== email),
                draft,
                []
              )
            }}
            type="button"
          >
            <X className="size-3" />
          </button>
        </span>
      ))}
      <input
        autoCapitalize="off"
        autoComplete="off"
        autoCorrect="off"
        autoFocus
        className="min-w-32 flex-1 border-0 bg-transparent p-0 py-0.5 outline-none placeholder:text-muted-foreground"
        id={id}
        // Text, not `email`: an email input trims the trailing space that ends an address here.
        inputMode="email"
        onBlur={() => draft.trim() && add(draft)}
        onChange={event => onDraftChange(event.target.value)}
        onKeyDown={onKeyDown}
        placeholder={emails.length > 0 ? copy.sharePeopleMorePlaceholder : copy.sharePeoplePlaceholder}
        ref={inputRef}
        spellCheck={false}
        type="text"
        value={draft}
      />
    </div>
  )
}

/**
 * The Share panel: who can see an artifact, in one place. "Everyone in your organisation can view" is
 * applied here, as the user's own click. People typed into the field are invited on the Portal: Save
 * opens its share page with them filled in, and the user clicks Invite there (inviting someone is the
 * one change that can send the artifact outside the organisation, so it needs the user's browser
 * session, which an agent never holds). With `saveFirst` (a page not saved yet, `target` null, or one
 * changed since it was saved) Save and Copy link save the page first.
 */
export function ShareArtifactDialog({
  onOpenChange,
  open,
  saveFirst,
  suggestion,
  target,
  title
}: {
  onOpenChange: (open: boolean) => void
  open: boolean
  saveFirst?: () => Promise<ShareArtifactTarget>
  suggestion?: ShareSuggestion
  target: ShareArtifactTarget | null
  /** The page's title while it is not saved yet (otherwise the target's). */
  title?: string
}) {
  const { t } = useI18n()
  const copy = t.hostedArtifact
  const fieldId = useId()
  const sharing = useHostedArtifactSharing(open && target ? target.artifactId : null)
  const [emails, setEmails] = useState<string[]>([])
  const [draft, setDraft] = useState('')
  const [org, setOrg] = useState<boolean | null>(null)
  const [saving, setSaving] = useState(false)
  const [copied, setCopied] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Each opening starts from what the agent asked for (if anything) on top of the current sharing.
  useEffect(() => {
    if (open) {
      setEmails(parseShareEmails((suggestion?.emails ?? []).join(' ')).emails)
      setDraft('')
      setOrg(suggestion?.org === true ? true : null)
      setCopied(false)
      setError(null)
    }
  }, [open, suggestion])

  const orgOn = org ?? sharing?.org ?? false

  // The page's link, private until shared: a page not saved yet is saved first.
  const copyLink = async () => {
    setSaving(true)
    setError(null)

    try {
      const where = saveFirst ? await saveFirst() : target

      if (!where) {
        setError(copy.shareSaveFailed)

        return
      }

      await writeClipboardText(where.viewerUrl)
      setCopied(true)
    } catch {
      setError(copy.shareSaveFailed)
    } finally {
      setSaving(false)
    }
  }

  // The chips plus an address still being typed (Save counts it without an Enter first).
  const typed = addShareEmails(emails, draft)
  const status = target ? (sharing ? sharingLabel(copy, sharing) : copy.shareHint) : copy.shareSavesFirst

  const save = async () => {
    if (typed.invalid.length > 0) {
      setError(copy.shareInvalidEmails(typed.invalid.join(', ')))

      return
    }

    setEmails(typed.emails)
    setDraft('')

    const orgChanged = orgSwitchChanges(org, target, sharing)

    // Nothing chosen: nothing to save (a page not saved yet, or changed since, is not uploaded for it).
    if (!orgChanged && typed.emails.length === 0) {
      onOpenChange(false)

      return
    }

    setSaving(true)
    setError(null)

    try {
      const failed = await applyShare(copy, { emails: typed.emails, org: orgOn, orgChanged, saveFirst, target })

      if (failed) {
        setError(failed)
      } else {
        onOpenChange(false)
      }
    } catch {
      setError(copy.shareSaveFailed)
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-md" data-slot="share-artifact-dialog">
        <DialogHeader>
          <DialogTitle>{copy.shareDialogTitle(target?.title || title || copy.untitled)}</DialogTitle>
          <DialogDescription>{status}</DialogDescription>
        </DialogHeader>

        <div className="flex flex-col gap-1.5">
          <label className="text-sm font-medium" htmlFor={fieldId}>
            {copy.sharePeopleLabel}
          </label>
          <ShareEmailField
            copy={copy}
            draft={draft}
            emails={emails}
            id={fieldId}
            onChange={(nextEmails, nextDraft, invalid) => {
              setEmails(nextEmails)
              setDraft(nextDraft)
              setError(invalid.length > 0 ? copy.shareInvalidEmails(invalid.join(', ')) : null)
            }}
          />
          <span className="text-xs text-muted-foreground">{copy.sharePeopleHint}</span>
        </div>

        <label className="flex items-center justify-between gap-3 text-sm">
          <span>{copy.shareOrgSwitch}</span>
          <Switch checked={orgOn} data-slot="share-artifact-org" onCheckedChange={value => setOrg(value)} />
        </label>

        {target && (
          <Button
            className="h-auto justify-self-start p-0"
            onClick={() => openInBrowser(hostedArtifactShareUrl(target.viewerUrl))}
            size="sm"
            variant="link"
          >
            {copy.shareMoreOptions}
          </Button>
        )}

        {suggestion && <span className="text-xs text-muted-foreground">{copy.shareSuggested}</span>}
        {error && (
          <span className="text-xs text-destructive" role="alert">
            {error}
          </span>
        )}

        {/* Wraps rather than widening the panel: its body scrolls, so a wide row would scroll sideways. */}
        <DialogFooter className="flex-row flex-wrap items-center justify-between gap-y-2 sm:justify-between">
          <Button
            data-slot="share-artifact-copy-link"
            disabled={saving}
            onClick={() => void copyLink()}
            size="sm"
            variant="ghost"
          >
            {copied ? t.common.copied : copy.copyLink}
          </Button>
          <span className="ml-auto flex gap-1.5">
            <Button onClick={() => onOpenChange(false)} size="sm" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={saving} onClick={() => void save()} size="sm">
              {saving ? copy.shareSaving : typed.emails.length > 0 ? copy.shareInviteOnPortal : copy.shareSave}
            </Button>
          </span>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

/** A Share button that opens the Share panel for one artifact. */
export function ShareArtifactButton({
  className,
  suggestion,
  target
}: {
  className?: string
  suggestion?: ShareSuggestion
  target: ShareArtifactTarget
}) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)

  return (
    <>
      <Button
        className={className}
        data-slot="aui_hosted-artifact-share"
        onClick={() => setOpen(true)}
        size="sm"
        variant="outline"
      >
        {t.hostedArtifact.share}
      </Button>
      <ShareArtifactDialog onOpenChange={setOpen} open={open} suggestion={suggestion} target={target} />
    </>
  )
}
