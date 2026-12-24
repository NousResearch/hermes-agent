import { useStore } from '@nanostores/react'
import { QueryClientContext } from '@tanstack/react-query'
import { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'

import { deleteEnvVar, getEnvVars, revealEnvVar, setEnvVar } from '@/hermes'
import { useI18n } from '@/i18n'
import { type IconComponent } from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { confirm } from '@/store/confirm'
import { $activeConnectionId } from '@/store/connections'
import { notify, notifyError } from '@/store/notifications'
import type { EnvVarInfo } from '@/types/hermes'

import { asText, includesQuery, redactedValue, withoutKey } from './helpers'
import { Pill } from './primitives'
import { useSettingsRequestScope } from './profile-scope'
import { scopedProfileSlot } from './scoped-cache-slot'
import type { EnvRowProps } from './types'

// Shared filter used by every credential surface (Providers + Keys pages):
// category gate first, then a free-text match across key name + description.
export function filterEnv(info: EnvVarInfo, key: string, q: string, cat: string, extra?: string): boolean {
  if (asText(info.category) !== cat) {
    return false
  }

  if (!q) {
    return true
  }

  return (
    key.toLowerCase().includes(q) ||
    includesQuery(info.description, q) ||
    Boolean(extra && extra.toLowerCase().includes(q))
  )
}

export function SettingsCategoryHeading({ count, icon: Icon, title }: CategoryHeadingProps) {
  return (
    <div className="mb-3 flex items-center gap-2 text-[length:var(--conversation-text-font-size)] font-medium">
      <Icon className="size-4 text-muted-foreground" />
      <span>{title}</span>
      {count && <Pill>{count}</Pill>}
    </div>
  )
}

// Owns the env-var fetch + the edit/reveal/save/delete lifecycle so multiple
// credential pages (Providers, Keys) share one source of truth and one set of
// mutation handlers instead of duplicating the plumbing. An optional `profile`
// targets another profile's env store (the shared settings "Applies to"
// scope); undefined keeps the app-wide active profile. Request-shaped on
// purpose: the API helpers treat an explicit `null` as "target the
// primary/default backend", which is never what a settings page means.
export function useEnvCredentials(
  requestedProfile?: string,
  { onCredentialsChanged }: UseEnvCredentialsOptions = {}
): UseEnvCredentials {
  const profile = useSettingsRequestScope(requestedProfile)
  const activeConnectionId = useStore($activeConnectionId)
  const cacheClient = useContext(QueryClientContext)
  const cacheKey = useMemo(
    () => ['env-vars-redacted', scopedProfileSlot(activeConnectionId, profile)] as const,
    [activeConnectionId, profile]
  )
  const { t } = useI18n()
  const credentials = t.settings.credentials
  const toolsets = t.settings.toolsets
  // Seed only redacted metadata (is_set / redacted_value) so revisiting
  // Providers or Tools & Keys paints immediately while revalidating below.
  // Plaintext `revealed` and `edits` are never cached.
  const [vars, setVars] = useState<Record<string, EnvVarInfo> | null>(
    () => cacheClient?.getQueryData<Record<string, EnvVarInfo>>(cacheKey) ?? null
  )
  const [edits, setEdits] = useState<Record<string, string>>({})
  const [revealed, setRevealed] = useState<Record<string, string>>({})
  const [saving, setSaving] = useState<string | null>(null)
  // One token per target profile, closed when the target changes: a reply that lands after the
  // switch belongs to the previous profile and must not paint onto the new one's same-named row.
  // Custom names that are not on disk: unsaved add-key drafts and custom keys removed this
  // session. Tracked by name, not `is_set` — a stored `NAME=` with an empty value is unset yet
  // still exists and must stay listed.
  const [drafts, setDrafts] = useState<ReadonlySet<string>>(() => new Set())
  const [scopeToken, setScopeToken] = useState({ closed: false })
  // Per-key write counter: a reveal that resolves after a later save, removal or hide of the same
  // key would otherwise repaint the old (or deleted) value.
  const writes = useRef<Record<string, number>>({})

  const bumpWrite = (key: string) => (writes.current[key] = (writes.current[key] ?? 0) + 1)

  // Best-effort cleanup of a retired localStorage flag (global "Show
  // advanced" toggle) — everything in these views is configuration-level.
  useEffect(() => {
    try {
      window.localStorage.removeItem('desktop.settings.keys.show_advanced')
    } catch {
      // Ignore — old key cleanup is best-effort.
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    const token = { closed: false }

    // Everything keyed by var name is dropped together with the reload: the
    // cached `vars`, plus any in-flight edit or revealed value. Those maps are
    // keyed by name alone, so leaving a draft behind after the target profile
    // changed left its Save button live — writing the value into the profile
    // now being targeted instead of the one it was typed for.
    setScopeToken(token)
    setVars(cacheClient?.getQueryData<Record<string, EnvVarInfo>>(cacheKey) ?? null)
    setEdits({})
    setRevealed({})
    setDrafts(new Set())

    void (async () => {
      try {
        const next = await getEnvVars(profile)

        if (!cancelled) {
          cacheClient?.setQueryData(cacheKey, next)
          setVars(next)
        }
      } catch (err) {
        notifyError(err, t.settings.keys.failedLoad)
      }
    })()

    return () => {
      cancelled = true
      token.closed = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reload per target profile; copy is stable
  }, [cacheClient, cacheKey, profile])

  function patchVar(key: string, patch: Partial<Pick<EnvVarInfo, 'is_set' | 'redacted_value'>>, { removeFromCache = false } = {}) {
    const fallbackRow = vars?.[key]
    setVars(c => (c ? { ...c, [key]: { ...c[key], ...patch } } : c))
    // Update only the persisted key in the server-row cache so unsaved drafts stay out.
    cacheClient?.setQueryData<Record<string, EnvVarInfo>>(cacheKey, prev => {
      if (!prev) {
        return prev
      }

      if (removeFromCache) {
        return withoutKey(prev, key)
      }

      const base = prev[key] ?? fallbackRow

      return base ? { ...prev, [key]: { ...base, ...patch } } : prev
    })
  }

  // Settings search caches its own GET /api/env; custom keys enter and leave it on every write.
  function invalidateEnvConsumers(requested: { closed: boolean }) {
    void queryClient.invalidateQueries({ queryKey: ['model-options'] })
    void queryClient.invalidateQueries({ queryKey: ['desktop-settings-search-env-vars'] })
    void cacheClient?.invalidateQueries({ queryKey: ['env-vars-redacted'] })
    // Env-backed account cards read their `logged_in` from the OAuth provider list. Re-read it
    // here so Keys → Accounts never shows the state from before the key was saved. A failed
    // refresh must never turn a successful write into an error toast. A write that landed after
    // the target profile changed belongs to the previous profile: re-reading the accounts list
    // then would repaint the new profile's cards from the old profile's write.
    if (requested.closed) {
      return
    }

    try {
      void Promise.resolve(onCredentialsChanged?.()).catch(() => undefined)
    } catch {
      // The write already succeeded; the next mount re-reads the accounts list.
    }
  }

  function markDraft(key: string, draft: boolean) {
    setDrafts(c => {
      if (c.has(key) === draft) {
        return c
      }

      const next = new Set(c)

      if (draft) {
        next.add(key)
      } else {
        next.delete(key)
      }

      return next
    })
  }

  function clearLocalState(key: string, editKey = key) {
    setEdits(c => withoutKey(c, editKey))
    setRevealed(c => withoutKey(c, key))
  }

  async function handleSave(key: string, editKey = key) {
    const value = edits[editKey]

    if (!value) {
      return
    }

    setSaving(key)
    bumpWrite(key)
    const requested = scopeToken

    try {
      await setEnvVar(key, value, profile)

      // The write landed in the profile it was typed for; a switch since then owns the rows.
      if (!requested.closed) {
        patchVar(key, { is_set: true, redacted_value: redactedValue(value) })
        markDraft(key, false)
        clearLocalState(key, editKey)
      }

      invalidateEnvConsumers(requested)
      notify({ kind: 'success', title: toolsets.savedTitle, message: toolsets.savedMessage(key) })
    } catch (err) {
      notifyError(err, toolsets.failedSave(key))
    } finally {
      setSaving(null)
    }
  }

  // Direct save for a known value (no edit-state round-trip) — used by the
  // onboarding-style key form, which owns its own input. Returns a result so
  // the form can surface inline errors instead of only toasting.
  async function saveValue(key: string, value: string): Promise<{ message?: string; ok: boolean }> {
    const trimmed = value.trim()

    if (!trimmed) {
      return { message: credentials.enterValueFirst, ok: false }
    }

    setSaving(key)
    bumpWrite(key)
    const requested = scopeToken

    try {
      await setEnvVar(key, trimmed, profile)

      if (!requested.closed) {
        patchVar(key, { is_set: true, redacted_value: redactedValue(trimmed) })
        markDraft(key, false)
        clearLocalState(key)
      }

      invalidateEnvConsumers(requested)
      notify({ kind: 'success', message: toolsets.savedMessage(key), title: toolsets.savedTitle })

      return { ok: true }
    } catch (err) {
      notifyError(err, toolsets.failedSave(key))

      return { message: err instanceof Error ? err.message : credentials.couldNotSave, ok: false }
    } finally {
      setSaving(null)
    }
  }

  // Register a user-added custom key: insert a pending, not-yet-persisted row
  // shaped exactly like the backend's `custom` rows (GET /api/env synthesises
  // those for .env keys outside every catalog) and open it for editing. The
  // value is NOT written yet — the user types one and saves, and the normal
  // handleSave → setEnvVar path persists it; the row then round-trips back
  // from the backend as a durable custom row. An unsaved row is a draft: the
  // Keys page lists it only while its editor is open (see isListed).
  function addKey(key: string) {
    if (!key || (vars?.[key] && !drafts.has(key))) {
      return
    }

    markDraft(key, true)

    setVars(c =>
      c && c[key]
        ? c
        : {
            ...(c ?? {}),
            [key]: {
              advanced: false,
              category: 'custom',
              description: '',
              is_password: true,
              is_set: false,
              redacted_value: null,
              tools: [],
              url: null
            }
          }
    )
    setEdits(c => ({ ...c, [key]: '' }))
  }

  async function handleClear(key: string, editKey = key) {
    if (!(await confirm({ destructive: true, title: toolsets.removeConfirm(key) }))) {
      return
    }

    setSaving(key)
    bumpWrite(key)
    const requested = scopeToken

    try {
      await deleteEnvVar(key, profile)

      if (!requested.closed) {
        const isCustom = asText(vars?.[key]?.category) === 'custom'
        patchVar(key, { is_set: false, redacted_value: null }, { removeFromCache: isCustom })
        // The backend lists custom keys only while they are on disk, so a removed one goes too.
        markDraft(key, isCustom)
        clearLocalState(key, editKey)
      }

      invalidateEnvConsumers(requested)
      notify({ kind: 'success', title: toolsets.removedTitle, message: toolsets.removedMessage(key) })
    } catch (err) {
      notifyError(err, toolsets.failedRemove(key))
    } finally {
      setSaving(null)
    }
  }

  async function handleReveal(key: string) {
    if (revealed[key] !== undefined) {
      bumpWrite(key)
      setRevealed(c => withoutKey(c, key))

      return
    }

    const requested = scopeToken
    const write = writes.current[key] ?? 0

    try {
      const result = await revealEnvVar(key, profile)

      if (!requested.closed && (writes.current[key] ?? 0) === write) {
        setRevealed(c => ({ ...c, [key]: result.value }))
      }
    } catch (err) {
      notifyError(err, toolsets.failedReveal(key))
    }
  }

  // A draft is listed only while its editor is open, so Esc on a mistaken name leaves no row.
  const isListed = useCallback((key: string) => !drafts.has(key) || edits[key] !== undefined, [drafts, edits])

  // On disk, so Remove has something to delete: a set key, or a custom row that is no draft (the
  // backend lists custom keys only while they are in .env, an empty `NAME=` included).
  const isStored = useCallback(
    (key: string) => {
      const info = vars?.[key]

      return Boolean(info && (info.is_set || (asText(info.category) === 'custom' && !drafts.has(key))))
    },
    [drafts, vars]
  )

  return {
    addKey,
    isListed,
    isStored,
    saveValue,
    vars,
    rowProps: {
      edits,
      revealed,
      saving,
      setEdits,
      onSave: handleSave,
      onClear: handleClear,
      onReveal: handleReveal
    }
  }
}

interface CategoryHeadingProps {
  count?: string
  icon: IconComponent
  title: string
}

interface UseEnvCredentialsOptions {
  /** Re-read state that derives from env credentials (provider/account cards) after a write. */
  onCredentialsChanged?: () => Promise<void> | void
}

interface UseEnvCredentials {
  addKey: (key: string) => void
  isListed: (key: string) => boolean
  isStored: (key: string) => boolean
  rowProps: Omit<EnvRowProps, 'varKey' | 'info'>
  saveValue: (key: string, value: string) => Promise<{ message?: string; ok: boolean }>
  vars: Record<string, EnvVarInfo> | null
}
