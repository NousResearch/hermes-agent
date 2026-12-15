/**
 * SITE DATA: what the page's site has stored in this Browser tab's jar, and a
 * way to clear just that site.
 *
 * The jar belongs to the tab's owning agent (profile), so the dialog names it:
 * clearing here never signs another site or another agent out. It keeps the
 * three kinds of sign-in apart, because they come back differently: cookies the
 * site set (cleared), the subset imported from the user's real browser (a
 * re-import would sign them back in unless the site is kept out), and saved
 * logins in the Credential Vault (never touched; the key button still fills
 * them). Electron main does the inspect and the clear; the renderer only sees
 * counts.
 */

import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { readUseRealProfile } from '@/app/settings/browser-real-profile-panel'
import { Checkbox } from '@/components/ui/checkbox'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import type { PreviewSiteDataSummary } from '@/global'
import { useI18n } from '@/i18n'
import { notify } from '@/store/notifications'
import { $profiles, defaultAgentDisplayName, profileLabel } from '@/store/profile'
import { $connection } from '@/store/session'

interface PreviewSiteDataDialogProps {
  open: boolean
  onClose: () => void
  /** Reload the page after a clear, so it shows the signed-out state at once. */
  onCleared: () => void
  /** The owning agent's profile key: the same key the tab's partition is derived from. */
  profile: string
  url: string
}

export function canInspectPreviewSiteData(): boolean {
  return Boolean(window.hermesDesktop?.inspectPreviewSiteData && window.hermesDesktop?.clearPreviewSiteData)
}

export function PreviewSiteDataDialog({ open, onClose, onCleared, profile, url }: PreviewSiteDataDialogProps) {
  const { t } = useI18n()
  const copy = t.preview.web
  const [summary, setSummary] = useState<null | PreviewSiteDataSummary>(null)
  const [keepOut, setKeepOut] = useState(false)
  const profiles = useStore($profiles)
  const local = useStore($connection)?.mode === 'local'
  const { data: config } = useHermesConfigRecord(profile, open)
  const importOn = local && readUseRealProfile(config)
  const owner = profiles.find(row => row.name === profile)
  const agent = owner ? profileLabel(owner) : defaultAgentDisplayName(profile)

  useEffect(() => {
    if (!open) {
      setSummary(null)

      return
    }

    let live = true

    void window.hermesDesktop
      ?.inspectPreviewSiteData?.({ profile, url })
      .then(result => {
        if (live) {
          setSummary(result)
          setKeepOut(result.excluded)
        }
      })
      .catch(() => live && setSummary({ host: '', cookies: 0, imported: 0, excluded: false }))

    return () => {
      live = false
    }
  }, [open, profile, url])

  const host = summary?.host ?? ''

  const clear = async () => {
    const result = await window.hermesDesktop?.clearPreviewSiteData?.({ exclude: keepOut, profile, url })

    if (!result) {
      throw new Error(copy.siteDataFailed)
    }

    notify({ kind: 'info', title: copy.siteDataCleared(result.host), message: copy.siteDataClearedMessage(result.cleared) })
    onCleared()
  }

  const reimport = keepOut
    ? copy.siteDataReimportExcluded
    : importOn
      ? copy.siteDataReimportOn
      : copy.siteDataReimportOff

  return (
    <ConfirmDialog
      busyLabel={copy.siteDataClearing}
      confirmLabel={copy.siteDataClear}
      description={summary ? (host ? copy.siteDataScope(agent) : copy.siteDataNone) : copy.siteDataLoading}
      destructive
      onClose={onClose}
      onConfirm={host ? clear : onClose}
      open={open}
      title={copy.siteDataTitle(host || url)}
    >
      {summary && host ? (
        <div className="grid gap-2 text-sm text-muted-foreground" data-slot="preview-site-data">
          <p data-site-data="cookies">
            {copy.siteDataCookies(summary.cookies)}
            {summary.imported > 0 ? ` ${copy.siteDataImported(summary.imported)}` : ''}
          </p>
          <p data-site-data="vault">{copy.siteDataVault}</p>
          <p data-site-data="reimport">{reimport}</p>
          {importOn || summary.excluded ? (
            <label className="flex items-center gap-2 text-foreground">
              <Checkbox checked={keepOut} data-site-data="keep-out" onCheckedChange={value => setKeepOut(value === true)} />
              <span>{copy.siteDataKeepOut}</span>
            </label>
          ) : null}
        </div>
      ) : null}
    </ConfirmDialog>
  )
}
