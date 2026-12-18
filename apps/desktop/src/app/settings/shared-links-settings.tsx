import { useCallback, useEffect, useState } from 'react'

import {
  forgetSharedLinks,
  listSharedLinks,
  revokeSharedLinks,
  type SharedLink,
  sharedLinkKey,
  type SharedLinkRef,
  verifySharedLinks
} from '@/api/shared-links'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { useI18n } from '@/i18n'
import { isMissingRestEndpoint } from '@/lib/gateway-rpc'
import { Link2, Loader2, RefreshCw, Trash2 } from '@/lib/icons'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'

import { EmptyState, ListRow, SettingsSkeleton } from './primitives'

interface Failure {
  failed: SharedLinkRef[]
  total: number
}

/** Every link this agent shared, with bulk revoke that survives a provider being unreachable: the
 *  items it could not delete stay shared, are listed in a banner and can be retried. */
export function SharedLinksSettings() {
  const { t } = useI18n()
  const c = t.settings.sessions.sharedLinks
  const [links, setLinks] = useState<null | SharedLink[]>(null)
  const [unsupported, setUnsupported] = useState(false)
  const [selected, setSelected] = useState<Set<string>>(() => new Set())
  const [busy, setBusy] = useState(false)
  const [failure, setFailure] = useState<Failure | null>(null)

  const load = useCallback(async () => {
    try {
      setLinks((await listSharedLinks()).links)
    } catch (err) {
      if (isMissingRestEndpoint(err)) {
        setUnsupported(true)
      } else {
        notifyError(err, c.failedLoad)
      }

      setLinks([])
    }
  }, [c.failedLoad])

  useEffect(() => {
    void load()
  }, [load])

  const live = (links ?? []).filter(link => link.status === 'shared')

  const revoke = useCallback(
    async (items: SharedLinkRef[], { ask }: { ask: boolean }) => {
      if (!items.length) {
        return
      }

      if (
        ask &&
        !(await confirm({
          confirmLabel: c.revoke,
          description: c.recipientCopies,
          destructive: true,
          title: c.revokeConfirmTitle(items.length)
        }))
      ) {
        return
      }

      setBusy(true)

      try {
        const { results } = await revokeSharedLinks(items)
        const failed = results.filter(r => !r.ok)
        const done = results.length - failed.length
        setFailure(failed.length ? { failed, total: results.length } : null)
        setSelected(new Set(failed.map(sharedLinkKey)))

        if (done) {
          notify({ durationMs: 4_000, kind: 'success', message: `${c.revokedCount(done)} ${c.recipientCopies}` })
        }
      } catch (err) {
        notifyError(err, c.revokeFailed)
      } finally {
        setBusy(false)
        await load()
      }
    },
    [c, load]
  )

  const runOne = useCallback(
    async (action: 'check' | 'forget', link: SharedLink) => {
      if (
        action === 'forget' &&
        !(await confirm({ confirmLabel: c.forget, description: c.forgetBody, title: c.forgetTitle }))
      ) {
        return
      }

      setBusy(true)

      try {
        const { results } = await (action === 'check' ? verifySharedLinks : forgetSharedLinks)([link])

        if (!results[0]?.ok) {
          notifyError(new Error(results[0]?.error ?? ''), action === 'check' ? c.checkFailed : c.forgetFailed)
        }
      } catch (err) {
        notifyError(err, action === 'check' ? c.checkFailed : c.forgetFailed)
      } finally {
        setBusy(false)
        await load()
      }
    },
    [c, load]
  )

  if (unsupported) {
    return <EmptyState description={c.unsupported} title={c.title} />
  }

  if (links === null) {
    return <SettingsSkeleton inline sections={[{ rows: 2 }]} />
  }

  if (!links.length) {
    return <EmptyState description={c.emptyDesc} title={c.emptyTitle} />
  }

  const chosen = live.filter(link => selected.has(sharedLinkKey(link)))
  const allChosen = live.length > 0 && chosen.length === live.length

  const toggle = (key: string, on: boolean) =>
    setSelected(prev => {
      const next = new Set(prev)

      if (on) {
        next.add(key)
      } else {
        next.delete(key)
      }

      return next
    })

  return (
    <div className="grid gap-2" data-slot="shared-links">
      <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{c.intro}</p>

      {failure && (
        <div
          className="flex items-center justify-between gap-3 rounded-lg border border-(--ui-border-destructive,var(--destructive)) px-3 py-2"
          role="alert"
        >
          <span>{c.partialFailure(failure.failed.length, failure.total)}</span>
          <Button
            disabled={busy}
            onClick={() => void revoke(failure.failed, { ask: false })}
            size="sm"
            variant="secondary"
          >
            <RefreshCw className="size-3.5" />
            <span>{c.retryFailed}</span>
          </Button>
        </div>
      )}

      <div className="flex items-center justify-between gap-2">
        <label className="flex items-center gap-2">
          <Checkbox
            aria-label={c.selectAll}
            checked={allChosen}
            disabled={busy || !live.length}
            onCheckedChange={on => setSelected(on === true ? new Set(live.map(sharedLinkKey)) : new Set())}
          />
          <span>{c.selectAll}</span>
        </label>
        <Button
          disabled={busy || !chosen.length}
          onClick={() => void revoke(chosen, { ask: true })}
          size="sm"
          variant="destructive"
        >
          {busy ? <Loader2 className="size-3.5 animate-spin" /> : <Trash2 className="size-3.5" />}
          <span>{c.revokeSelected(chosen.length)}</span>
        </Button>
      </div>

      <div className="grid gap-1">
        {links.map(link => {
          const key = sharedLinkKey(link)
          const revoked = link.status === 'revoked'

          const state = revoked
            ? c.statusRevoked
            : link.verified_status === 'gone'
              ? c.verifiedGone
              : link.verified_status === 'live'
                ? c.verifiedLive
                : c.statusShared

          return (
            <ListRow
              action={
                <div className="flex items-center gap-1.5">
                  {!revoked && link.last_error && (
                    <Button
                      disabled={busy}
                      onClick={() => void revoke([link], { ask: false })}
                      size="sm"
                      variant="secondary"
                    >
                      {c.retry}
                    </Button>
                  )}
                  {!revoked && (
                    <Button disabled={busy} onClick={() => void runOne('check', link)} size="sm" variant="ghost">
                      {c.check}
                    </Button>
                  )}
                  <Button disabled={busy} onClick={() => void runOne('forget', link)} size="sm" variant="ghost">
                    {c.forget}
                  </Button>
                </div>
              }
              below={
                link.last_error && !revoked ? (
                  <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-destructive,var(--destructive))">
                    {c.lastError(link.last_error)}
                  </p>
                ) : undefined
              }
              description={`${link.provider_title} · ${c.audienceLink} · ${c.chats(link.sessions)}`}
              hint={`${state}${link.created ? ` · ${link.created.slice(0, 10)}` : ''}`}
              key={key}
              title={
                <span className="flex min-w-0 items-center gap-2">
                  {!revoked && (
                    <Checkbox
                      aria-label={c.select(link.remote_id)}
                      checked={selected.has(key)}
                      disabled={busy}
                      onCheckedChange={on => toggle(key, on === true)}
                    />
                  )}
                  <Link2 className="size-3.5 shrink-0" />
                  <span className="truncate">{link.url || link.remote_id}</span>
                </span>
              }
            />
          )
        })}
      </div>
    </div>
  )
}
