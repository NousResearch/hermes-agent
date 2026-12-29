import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useState } from 'react'

import type { PreviewSigninsResult } from '@/global'
import { getBrowserRealProfile, type ProfileScope, saveHermesConfigRecord } from '@/hermes'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { claimPreviewSigninsSync, syncPreviewSignins } from '@/lib/preview-signins'
import { realProfileUnavailableText } from '@/lib/real-profile-unavailable'
import { notify, notifyError } from '@/store/notifications'
import type { HermesConfigRecord } from '@/types/hermes'
import type { RealProfileCandidates } from '@/types/real-profile'

import { hermesConfigCacheWriter, useHermesConfigRecord } from '../hooks/use-config-record'
import { useHostScopedQuery, useHostSupport } from '../hooks/use-host-support'

import { RowFootnoteAction, ToggleRow } from './primitives'
import { currentCandidates, readStringSetting, RealProfilePickers } from './real-profile-pickers'

interface BrowserRealProfilePanelProps {
  /** Capabilities profile-scope override — the toggle reads/writes THIS
   *  profile's config.yaml instead of the app-wide active one. */
  profile?: ProfileScope
  /** Saves `browser.*` keys for a page that holds its own config draft: through that draft's queue, which also
   *  updates the shared cache. Without it the panel writes (and optimistically caches) them itself. */
  save?: (patch: Record<string, unknown>) => Promise<unknown>
}

function browserSection(record: Record<string, unknown> | undefined): Record<string, unknown> {
  const browser = record?.browser

  return browser && typeof browser === 'object' && !Array.isArray(browser)
    ? (browser as Record<string, unknown>)
    : {}
}

/** Shared with the Browser pane's first-open consent prompt, so both surfaces
 *  agree on what "on" means for `browser.use_real_profile`. */
export function readUseRealProfile(record: Record<string, unknown> | undefined): boolean {
  return Boolean(browserSection(record).use_real_profile)
}

/** What the machine running Hermes can browse as, for `profile`. One cache slot per gateway and profile:
 *  each resolves to its own browser. */
const CANDIDATES_KEY = 'browser-real-profile'

export function useRealProfileCandidates(
  profile: ProfileScope | undefined,
  config: Record<string, unknown> | undefined,
  enabled = true
) {
  const query = useHostScopedQuery(CANDIDATES_KEY, profile, getBrowserRealProfile, {
    enabled,
    // The fix for a missing row happens outside Hermes (install or open that browser once).
    refetchOnWindowFocus: 'always',
    staleTime: 30_000
  })

  const { data, refetch } = query
  const browser = readStringSetting(config, 'real_profile_browser')
  const pin = readStringSetting(config, 'real_profile_pin')
  // The choice was changed outside this app (config.yaml, the CLI, the agent). A save here refreshes by itself.
  const outdated = Boolean(enabled && config && data && !data.superseded && !currentCandidates(data, config))

  // Once per change: an answer that still disagrees leaves these as they are.
  useEffect(() => {
    if (outdated) {
      void refetch()
    }
  }, [browser, outdated, pin, refetch])

  return query
}

/**
 * Real-profile browsing controls, rendered at the top of the Capabilities →
 * Tools → Browser detail pane: the `browser.use_real_profile` consent toggle
 * plus pickers for WHICH browser and WHICH profile inside it
 * the agent borrows logins from (`browser.real_profile_browser` /
 * `browser.real_profile_pin`).
 *
 * Unpinned, the snapshot follows the OS default browser and its last-used
 * profile, so "whichever you touched last" decides the agent's identity. The
 * pickers show before consent too: with a Firefox default, picking an installed
 * Chrome is what makes the switch usable.
 *
 * Every write is a sparse patch through the deep-merging PUT /api/config, and
 * re-imports the in-app Browser tab's sign-ins when the switch is on (Electron
 * main does it for a local backend; off removes them). The candidate list comes
 * from the gateway that would launch the browser, so a remote one lists its own.
 */
export function BrowserRealProfilePanel({ profile, save }: BrowserRealProfilePanelProps) {
  const { t } = useI18n()
  const copy = t.settings.toolsets.browserRealProfile
  const pickerCopy = copy.picker
  const { data: config, writeScope } = useHermesConfigRecord(profile)
  const setConfig = hermesConfigCacheWriter(profile)
  const [busy, setBusy] = useState(false)
  const [importing, setImporting] = useState(false)

  const enabled = readUseRealProfile(config)
  const support = useHostSupport(profile)

  const reportSignins = useCallback(
    (result: null | PreviewSigninsResult, announce: boolean) => {
      if (!result) {
        return
      }

      if (result.status === 'error') {
        notify({ kind: 'warning', title: copy.signinsFailed, message: result.error || '' })
      } else if (result.status === 'imported' && (announce || result.imported > 0)) {
        notify({ kind: 'info', title: copy.signinsImportedTitle, message: copy.signinsImported(result.imported) })
      } else if (result.status === 'remote' && announce) {
        notify({ kind: 'info', title: copy.signinsImportedTitle, message: copy.signinsRemote })
      }
    },
    [copy]
  )

  /** Bring the in-app sign-ins in line with the switch. Turning it on starts a browser, which takes seconds. */
  const syncSignins = useCallback(
    async (on: boolean, announce: boolean) => {
      setImporting(on)

      try {
        reportSignins(await syncPreviewSignins(on, writeScope), announce)
      } catch (err) {
        notifyError(err, copy.signinsFailed)
      } finally {
        setImporting(false)
      }
    },
    [copy, reportSignins, writeScope]
  )

  const reimport = useCallback(async () => {
    setBusy(true)
    await syncSignins(true, true)
    setBusy(false)
  }, [syncSignins])

  const queryClient = useQueryClient()
  const { data: candidates, error: candidatesError } = useRealProfileCandidates(profile, config)

  /** From here on the cached answer is for an earlier choice, in every surface that shows it. It keeps listing what
   *  is installed, so the pickers stay usable even when no newer answer ever arrives. */
  const supersedeCandidates = useCallback(
    () =>
      queryClient.setQueriesData<RealProfileCandidates>({ queryKey: [CANDIDATES_KEY] }, data =>
        data ? { ...data, superseded: true } : data
      ),
    [queryClient]
  )

  const refetchCandidates = useCallback(
    () => queryClient.invalidateQueries({ queryKey: [CANDIDATES_KEY] }),
    [queryClient]
  )

  /** Persist `browser.*` keys, rolling the cache back on failure; then bring the in-app sign-ins in line. */
  const writeBrowserSettings = useCallback(
    async (patch: Record<string, unknown>, toast?: { title: string; message: string }) => {
      if (!config) {
        return
      }

      const next: HermesConfigRecord = { ...config, browser: { ...browserSection(config), ...patch } }
      const on = readUseRealProfile(next)
      // Choosing a browser with the switch off imports nothing.
      const syncs = on || 'use_real_profile' in patch
      const releaseClaim = syncs ? claimPreviewSigninsSync(on, writeScope) : undefined

      setBusy(true)
      supersedeCandidates()

      try {
        if (save) {
          await save(patch)
        } else {
          setConfig(next)
          // Sparse patch: PUT /api/config deep-merges, and echoing the cached
          // snapshot would overwrite keys other surfaces changed since it loaded.
          await saveHermesConfigRecord({ browser: patch }, writeScope ?? profile)
        }
      } catch (err) {
        releaseClaim?.()

        if (!save) {
          setConfig(config)
        }

        void refetchCandidates()
        notifyError(err, copy.failedSave)
        setBusy(false)

        return
      }

      if (toast) {
        notify({ kind: 'info', title: toast.title, message: toast.message })
      }

      // The resolved identity is computed server-side from these very keys. An answer that came in during the save
      // was for the previous ones.
      supersedeCandidates()
      void refetchCandidates()

      // After the save: the backend re-checks the keys it just wrote before exporting anything.
      if (syncs) {
        await syncSignins(on, false)
      }

      setBusy(false)
    },
    [config, copy, profile, refetchCandidates, save, setConfig, supersedeCandidates, syncSignins, writeScope]
  )

  const toggle = (on: boolean) =>
    writeBrowserSettings(
      { use_real_profile: on },
      {
        title: on ? copy.enabledTitle : copy.disabledTitle,
        message: on ? copy.enabledMessage : copy.disabledMessage
      }
    )

  // A cloud agent has nothing to pick from; anywhere else the user can fix the choice right here.
  const pickable = Boolean(candidates?.supported && candidates.browsers.some(row => row.installed && row.has_profile))

  // This profile's own answer wins over the machine-wide status, once it answers for the saved choice. A switch
  // already on can always be turned off.
  const current = currentCandidates(candidates, config)
  const usable = candidates ? Boolean(current?.resolved_profile && !current.error) : support.realBrowserProfile
  const unsupported = !usable && !enabled

  return (
    <div className="grid gap-1">
      <ToggleRow
        below={
          importing ? (
            <p
              className="mt-1.5 flex items-center gap-1.5 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)"
              role="status"
            >
              <Loader2 className="size-3 animate-spin" />
              {copy.importingSignins}
            </p>
          ) : enabled ? (
            <RowFootnoteAction onClick={() => void reimport()}>{copy.reimportSignins}</RowFootnoteAction>
          ) : undefined
        }
        checked={enabled}
        description={
          unsupported && !pickable
            ? realProfileUnavailableText(copy, support.realBrowserProfileBlocker)
            : copy.description
        }
        disabled={busy || !config || unsupported}
        label={copy.label}
        onChange={on => void toggle(on)}
      />

      {(enabled || (candidates && !current)) && Boolean(candidatesError) && (
        <p className="px-1 pb-2 text-[0.68rem] text-ds-warning">{pickerCopy.failedLoad}</p>
      )}

      {candidates && pickable && (
        <RealProfilePickers
          candidates={candidates}
          config={config}
          disabled={busy || !config}
          enabled={enabled}
          onChange={patch => void writeBrowserSettings(patch)}
        />
      )}
    </div>
  )
}
