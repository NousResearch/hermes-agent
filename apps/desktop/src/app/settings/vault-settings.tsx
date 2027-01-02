import { useStore } from '@nanostores/react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import { useSearchParams } from 'react-router'

import { VAULT_UNLOCK_REQUEST_TIMEOUT_MS } from '@/api/client'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { triggerHaptic } from '@/lib/haptics'
import { KeyRound } from '@/lib/icons'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import { $gatewayState } from '@/store/session'
import { $settingsScopeProfile } from '@/store/settings-scope'

import { CONTROL_TEXT } from './constants'
import { settingsScopeProfile, useSettingsOwner, useSettingsRequestScope } from './profile-scope'
import { VaultCredentialRow, VaultLayout, VaultSourceRow } from './vault-rows'

// Vault data is private to one (connection, profile); the cache key carries that owner so a
// late response from profile A can never paint under profile B.
export const vaultOwnerKey = (connectionId: null | string, profile: string) => `${connectionId ?? ''}::${profile}`
const vaultQueryKey = (owner: string) => ['vault-items', owner] as const
const vaultSourcesQueryKey = (owner: string) => ['vault-sources', owner] as const

// A lock in another window or an expired manager session sends no event.
const SOURCES_POLL_MS = 30_000

/** Backends whose logins need an unlock: the password managers `vault.sources` reports. */
const LOCKING_BACKENDS = ['bitwarden', 'onepassword']

export type VaultSourceName = 'bitwarden' | 'local' | 'onepassword'

/** One login source as reported by `vault.sources` — the backend is authoritative for enabled/unlocked. */
export interface VaultSource {
  name: VaultSourceName
  display_name: string
  enabled: boolean
  needs_unlock: boolean
  unlocked: boolean
  installed: boolean
}

export type VaultKind = 'address' | 'login' | 'payment'
const VAULT_KINDS: readonly VaultKind[] = ['login', 'payment', 'address']
const IDENTIFIER_TYPES = ['email', 'phone', 'username'] as const
type IdentifierType = (typeof IDENTIFIER_TYPES)[number]

export interface VaultItem {
  id: string
  kind: string
  label: string
  origin: null | string
  created_at: string
  revision?: null | number
  identifier?: null | string
  identifier_type?: null | string
  backend?: VaultSourceName
  has_otp?: boolean
}

/** Add-dialog prefill from a deep link (`/settings?tab=vault&kind=…`). NEVER secrets. */
export interface VaultPrefill {
  kind?: string
  label?: string
  origin?: string
}

function isVaultKind(value: string | undefined): value is VaultKind {
  return !!value && (VAULT_KINDS as readonly string[]).includes(value)
}

function isValidOrigin(value: string): boolean {
  try {
    const url = new URL(value)

    return (url.protocol === 'https:' || url.protocol === 'http:') && !!url.hostname
  } catch {
    return false
  }
}

const EMPTY_FORM = {
  kind: 'login' as VaultKind,
  label: '',
  origin: '',
  identifierType: 'email' as IdentifierType,
  identifier: '',
  password: '',
  otpSecret: '',
  cardNumber: '',
  cardName: '',
  expMonth: '',
  expYear: '',
  cvc: '',
  postal: '',
  line1: '',
  line2: '',
  city: '',
  state: '',
  country: ''
}

type VaultForm = typeof EMPTY_FORM

function buildSecret(form: VaultForm): Record<string, string> {
  if (form.kind === 'login') {
    // identifier_type/identifier are stored as agent-visible metadata by the
    // vault store; only the password stays in the encrypted secret payload.
    return {
      identifier_type: form.identifierType,
      identifier: form.identifier.trim(),
      password: form.password,
      ...(form.otpSecret.trim() ? { otp_secret: form.otpSecret.trim() } : {})
    }
  }

  if (form.kind === 'payment') {
    return {
      card_number: form.cardNumber.replace(/\s+/g, ''),
      cardholder_name: form.cardName.trim(),
      exp_month: form.expMonth.trim(),
      exp_year: form.expYear.trim(),
      cvc: form.cvc,
      billing_postal_code: form.postal.trim()
    }
  }

  const secret: Record<string, string> = {
    address_line1: form.line1.trim(),
    city: form.city.trim(),
    postal_code: form.postal.trim(),
    country: form.country.trim()
  }

  if (form.line2.trim()) {
    secret.address_line2 = form.line2.trim()
  }

  if (form.state.trim()) {
    secret.state = form.state.trim()
  }

  return secret
}

/** The Edit form's `vault.update` payload: secrets are never read back, so a secret field left
 *  blank is LEFT OUT (the backend keeps the saved value); a login's identifier always rides along. */
function buildEditSecret(form: VaultForm): Record<string, string> {
  const secret = Object.entries(buildSecret(form)).filter(([, value]) => value !== '')

  return Object.fromEntries(secret)
}

function editForm(item: VaultItem): VaultForm {
  const identifierType = (IDENTIFIER_TYPES as readonly string[]).includes(item.identifier_type ?? '')
    ? (item.identifier_type as IdentifierType)
    : EMPTY_FORM.identifierType

  return {
    ...EMPTY_FORM,
    kind: isVaultKind(item.kind) ? item.kind : EMPTY_FORM.kind,
    label: item.label,
    origin: item.origin ?? '',
    identifierType,
    identifier: item.identifier ?? ''
  }
}

/** The first problem with the Add/Edit form, as a `settings.vault` message key, or null. Every kind
 *  is filled only on the origin it was saved for; on Edit a blank password keeps the saved one, so
 *  only the identifier is required. */
function vaultFormProblem(
  form: VaultForm,
  editing: boolean
): 'labelRequired' | 'loginFieldsRequired' | 'originInvalid' | null {
  if (!form.label.trim()) {
    return 'labelRequired'
  }

  if (!isValidOrigin(form.origin.trim())) {
    return 'originInvalid'
  }

  if (form.kind === 'login' && (!form.identifier.trim() || (!editing && !form.password))) {
    return 'loginFieldsRequired'
  }

  return null
}

interface VaultSettingsProps {
  subpage?: string
  /** Shown after the vault's own sections once both reads have settled (the agent page's Advanced
   *  disclosure), so the sections loading in never push it down. */
  after?: ReactNode
}

function useVaultOwnerRequest() {
  // Every RPC uses the owner's socket and explicit profile: a bare profile name can
  // resolve onto the wrong machine when two connections both serve `default` (#94811).
  const settingsProfile = useStore($settingsScopeProfile)
  const activeConnection = useStore($activeConnectionId)
  const pinnedOwner = useSettingsOwner()
  const scopeProfile = settingsScopeProfile(useSettingsRequestScope(settingsProfile))
  const connectionId = pinnedOwner ? (pinnedOwner.connectionId ?? null) : activeConnection
  const owner = vaultOwnerKey(connectionId, scopeProfile)

  const requestGateway = useCallback(
    <T,>(method: string, params: Record<string, unknown> = {}, timeoutMs?: number) =>
      requestGatewayForAgent<T>(connectionId, scopeProfile, method, params, timeoutMs, undefined, {
        spawnPriority: 'foreground'
      }),
    [connectionId, scopeProfile]
  )

  return { owner, requestGateway }
}

/** Bumped whenever the Add/Edit dialog opens or closes. A save records it when sent, and its late
 *  answer touches the dialog only while that draft is still the open one: a save the user walked away
 *  from never closes, or writes its error into, the next Add/Edit draft. */
function useDraftGeneration() {
  const generation = useRef(0)

  return useMemo(
    () => ({
      bump: () => {
        generation.current += 1
      },
      capture: () => ({ draftGen: generation.current }),
      isCurrent: (sent?: { draftGen: number }) => sent?.draftGen === generation.current
    }),
    []
  )
}

export function VaultSettings({ after, subpage }: VaultSettingsProps = {}) {
  const { t } = useI18n()
  const v = t.settings.vault
  const gatewayState = useStore($gatewayState)
  const queryClient = useQueryClient()
  // The mount site keys the panel by this owner, so profile/connection switches
  // remount it and discard dialogs and secret drafts rather than relying on cleanup.
  const { owner, requestGateway } = useVaultOwnerRequest()

  const VAULT_QUERY_KEY = useMemo(() => vaultQueryKey(owner), [owner])
  const VAULT_SOURCES_QUERY_KEY = useMemo(() => vaultSourcesQueryKey(owner), [owner])
  const [searchParams, setSearchParams] = useSearchParams()

  const [addOpen, setAddOpen] = useState(false)
  // The item the Add dialog is editing (null = adding a new one); secrets are never prefilled.
  const [editing, setEditing] = useState<null | VaultItem>(null)
  const [form, setForm] = useState<VaultForm>(EMPTY_FORM)
  const [formError, setFormError] = useState<null | string>(null)
  const [pendingDelete, setPendingDelete] = useState<null | VaultItem>(null)
  const [unlockTarget, setUnlockTarget] = useState<null | VaultSource>(null)
  const [masterPassword, setMasterPassword] = useState('')
  const [unlockError, setUnlockError] = useState<null | string>(null)
  // Secrets never become mutation variables (react-query retains those after settle); they live
  // in refs the mutationFn consumes and wipes.
  const pendingMasterPassword = useRef('')
  const pendingSecret = useRef<null | Record<string, string>>(null)
  const draft = useDraftGeneration()

  const {
    data: sourcesData,
    isError: sourcesFailed,
    isPending: sourcesPending
  } = useQuery({
    enabled: gatewayState === 'open',
    queryKey: VAULT_SOURCES_QUERY_KEY,
    // Manager detection can change while this settings page is closed. Mark this
    // metadata query immediately stale so remount and closed-to-open recovery
    // refetch instead of honouring the shared 60s cache.
    staleTime: 0,
    refetchInterval: SOURCES_POLL_MS,
    refetchOnWindowFocus: true,
    queryFn: async () => {
      const result = await requestGateway<{ sources: VaultSource[] }>('vault.sources', {})
      const shown = queryClient.getQueryData<VaultSource[]>(VAULT_SOURCES_QUERY_KEY)
      const stillUnlocked = new Set(result.sources.filter(s => s.unlocked).map(s => s.name))

      // A manager that locked by itself takes its logins out of the list.
      if (shown?.some(s => s.unlocked && !stillUnlocked.has(s.name))) {
        void queryClient.invalidateQueries({ queryKey: VAULT_QUERY_KEY })
      }

      return result.sources
    }
  })

  const externalSources = useMemo(() => (sourcesData ?? []).filter(s => s.needs_unlock), [sourcesData])

  // The query client refetches on visibilitychange only; returning to an already visible window
  // (another app was in front) is a window focus, and the lock may have ended meanwhile.
  useEffect(() => {
    const refresh = () => void queryClient.invalidateQueries({ queryKey: VAULT_SOURCES_QUERY_KEY })
    window.addEventListener('focus', refresh)

    return () => window.removeEventListener('focus', refresh)
  }, [VAULT_SOURCES_QUERY_KEY, queryClient])

  const invalidateVault = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: VAULT_QUERY_KEY })
    void queryClient.invalidateQueries({ queryKey: VAULT_SOURCES_QUERY_KEY })
  }, [queryClient, VAULT_QUERY_KEY, VAULT_SOURCES_QUERY_KEY])

  const setSourceEnabled = useMutation({
    mutationFn: ({ name, enabled }: { name: VaultSourceName; enabled: boolean }) =>
      requestGateway<{ enabled: boolean }>('vault.source.set', { name, enabled }),
    onSuccess: invalidateVault,
    onError: err => notifyError(err, v.sources.toggleFailed)
  })

  const lockSource = useMutation({
    mutationFn: (name: VaultSourceName) => requestGateway<{ locked: boolean }>('vault.lock', { name }),
    onSuccess: invalidateVault
  })

  // The master password lives only in this dialog's state; it is cleared the moment the request
  // returns (success or failure) and never touches a store or the transcript.
  const closeUnlock = useCallback(() => {
    setUnlockTarget(null)
    setMasterPassword('')
    setUnlockError(null)
  }, [])

  // A manager that authenticates through its own app (1Password desktop-app integration) shows its own
  // approval prompt: ask the backend to unlock without a password first, and open the master-password
  // dialog only when the manager actually needs one (the backend then answers with an error).
  const probeUnlock = useMutation({
    mutationFn: (source: VaultSource) =>
      requestGateway<{ error?: string; unlocked: boolean }>(
        'vault.unlock',
        { name: source.name },
        VAULT_UNLOCK_REQUEST_TIMEOUT_MS
      ),
    onSuccess: (result, source) => {
      if (result.unlocked) {
        triggerHaptic('submit')
        notify({ kind: 'success', message: v.sources.unlocked(source.display_name) })
        invalidateVault()
      } else {
        // The manager app owns auth but did not approve; a master password cannot help.
        notify({ kind: 'error', message: result.error || v.sources.unlockTitle(source.display_name) })
      }
    },
    onError: (_err, source) => {
      setUnlockError(null)
      setUnlockTarget(source)
    }
  })

  const unlockSource = useMutation({
    mutationFn: ({ name }: { name: VaultSourceName }) => {
      const password = pendingMasterPassword.current
      pendingMasterPassword.current = ''

      return requestGateway<{ unlocked: boolean }>('vault.unlock', { name, password }, VAULT_UNLOCK_REQUEST_TIMEOUT_MS)
    },
    onSuccess: (_result, { name }) => {
      triggerHaptic('submit')
      const source = externalSources.find(s => s.name === name)
      notify({ kind: 'success', message: v.sources.unlocked(source?.display_name ?? name) })
      closeUnlock()
      invalidateVault()
    },
    onError: err => {
      setMasterPassword('')
      setUnlockError(err instanceof Error ? err.message : String(err))
    }
  })

  const { data, error, isPending } = useQuery({
    enabled: gatewayState === 'open',
    queryKey: VAULT_QUERY_KEY,
    queryFn: async () => {
      const result = await requestGateway<{ items: VaultItem[] }>('vault.list', {})

      return result.items
    }
  })

  useEffect(() => {
    if (error) {
      notifyError(error, v.loadFailed)
    }
  }, [error, v.loadFailed])

  // A password manager's logins show only while the latest sources read confirms it unlocked, so a
  // manager that locked by itself drops out even when refetching the list (or the sources) failed.
  const items = useMemo(() => {
    // Only password managers lock; browser-profile and plugin logins always show.
    const managers = new Set([...LOCKING_BACKENDS, ...externalSources.map(s => s.name)])
    const unlocked = new Set(sourcesFailed ? [] : externalSources.filter(s => s.unlocked).map(s => s.name))

    return (data ?? []).filter(item => !item.backend || !managers.has(item.backend) || unlocked.has(item.backend))
  }, [data, externalSources, sourcesFailed])

  // Clears the secret fields with the rest of the form — the password/CVC
  // never outlive the dialog.
  const closeAdd = useCallback(() => {
    draft.bump()
    setAddOpen(false)
    setEditing(null)
    setForm(EMPTY_FORM)
    setFormError(null)
  }, [draft])

  const openAdd = useCallback((prefill?: VaultPrefill) => {
    draft.bump()
    setForm({
      ...EMPTY_FORM,
      kind: isVaultKind(prefill?.kind) ? prefill.kind : 'login',
      label: prefill?.label ?? '',
      origin: prefill?.origin ?? ''
    })
    setFormError(null)
    setEditing(null)
    setAddOpen(true)
  }, [draft])

  const openEdit = useCallback((item: VaultItem) => {
    draft.bump()
    setForm(editForm(item))
    setFormError(null)
    setEditing(item)
    setAddOpen(true)
  }, [draft])

  // Deep link (`hermes://open/settings?tab=vault&kind=login&label=…&origin=…`,
  // e.g. relayed by the agent when a login is missing): open the Add dialog
  // pre-filled from the query params — metadata only, never a secret — then
  // drop the params so a refresh doesn't re-open it.
  useEffect(() => {
    const kind = searchParams.get('kind') ?? undefined
    const label = searchParams.get('label') ?? undefined
    const origin = searchParams.get('origin') ?? undefined

    if (!kind && !label && !origin) {
      return
    }

    openAdd({ kind, label, origin })
    const next = new URLSearchParams(searchParams)
    next.delete('kind')
    next.delete('label')
    next.delete('origin')
    setSearchParams(next, { replace: true })
  }, [openAdd, searchParams, setSearchParams])

  const invalidate = useCallback(
    () => queryClient.invalidateQueries({ queryKey: VAULT_QUERY_KEY }),
    [queryClient, VAULT_QUERY_KEY]
  )

  // A save's error goes into the dialog it came from; when the user has since moved on, a toast instead.
  const saveFailed = useCallback(
    (err: unknown, message: string, sent?: { draftGen: number }) => {
      if (draft.isCurrent(sent)) {
        setFormError(message)
      } else {
        notifyError(err, message, { durationMs: 0 })
      }
    },
    [draft]
  )

  const addMutation = useMutation({
    mutationFn: async (payload: { kind: VaultKind; label: string; origin?: string }) => {
      const secret = pendingSecret.current
      pendingSecret.current = null

      return requestGateway<{ id: string }>('vault.add', { ...payload, secret: secret ?? {} })
    },
    onMutate: draft.capture,
    onSuccess: (_data, _payload, sent) => {
      triggerHaptic('success')
      notify({ kind: 'info', message: v.added })

      if (draft.isCurrent(sent)) {
        closeAdd()
      }

      void invalidate()
    },
    onError: (err, _payload, sent) => saveFailed(err, String(err instanceof Error ? err.message : err), sent)
  })

  const updateMutation = useMutation({
    mutationFn: async (payload: { id: string; expected_revision?: number; label: string; origin: string }) => {
      const secret = pendingSecret.current
      pendingSecret.current = null

      return requestGateway<{ id: string }>('vault.update', { ...payload, secret: secret ?? {} })
    },
    onMutate: draft.capture,
    onSuccess: (_data, _payload, sent) => {
      triggerHaptic('success')
      notify({ kind: 'info', message: v.updated })

      if (draft.isCurrent(sent)) {
        closeAdd()
      }

      void invalidate()
    },
    // An older backend has no vault.update: say so and keep the draft. Nothing was written, and
    // a delete + re-add fallback could lose the item, so the user decides.
    onError: (err, _payload, sent) => {
      if (err && typeof err === 'object' && 'code' in err && err.code === 5195) {
        void invalidate()
        saveFailed(err, v.editOutdated, sent)

        return
      }

      saveFailed(err, isMissingRpcMethod(err) ? v.editUnsupported : String(err instanceof Error ? err.message : err), sent)
    }
  })

  const submitAdd = useCallback(() => {
    const problem = vaultFormProblem(form, editing !== null)
    setFormError(problem ? v[problem] : null)

    if (problem) {
      return
    }

    const origin = form.origin.trim()

    if (editing) {
      pendingSecret.current = buildEditSecret(form)
      updateMutation.mutate({
        id: editing.id,
        // Gateways that predate revisions reject unknown update parameters.
        ...(editing.revision == null ? {} : { expected_revision: editing.revision }),
        label: form.label.trim(),
        origin
      })

      return
    }

    pendingSecret.current = buildSecret(form)
    addMutation.mutate({ kind: form.kind, label: form.label.trim(), origin })
  }, [addMutation, editing, form, updateMutation, v])

  const deleteItem = useCallback(
    async (item: VaultItem) => {
      await requestGateway<{ removed: boolean }>('vault.remove', { id: item.id })
      triggerHaptic('success')
      void invalidate()
    },
    [invalidate, requestGateway]
  )

  const credentialRows = items.map(item => (
    <VaultCredentialRow
      item={item}
      key={item.id}
      onDelete={() => setPendingDelete(item)}
      onEdit={() => openEdit(item)}
      sources={externalSources}
    />
  ))

  const sourceRows = externalSources.map(source => (
    <VaultSourceRow
      key={source.name}
      lockPending={lockSource.isPending}
      onLock={() => lockSource.mutate(source.name)}
      onToggle={enabled => setSourceEnabled.mutate({ name: source.name, enabled })}
      onUnlock={() => probeUnlock.mutate(source)}
      source={source}
      togglePending={setSourceEnabled.isPending}
      unlockPending={probeUnlock.isPending}
    />
  ))

  const dialogs = (
    <>
      {/* Unlock dialog */}
      <Dialog onOpenChange={open => !open && closeUnlock()} open={unlockTarget !== null}>
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle icon={KeyRound}>{v.sources.unlockTitle(unlockTarget?.display_name ?? '')}</DialogTitle>
            <DialogDescription>{v.sources.unlockDescription}</DialogDescription>
          </DialogHeader>
          <form
            className="grid gap-3"
            onSubmit={e => {
              e.preventDefault()

              if (unlockTarget && masterPassword) {
                pendingMasterPassword.current = masterPassword
                setMasterPassword('')
                unlockSource.mutate({ name: unlockTarget.name })
              }
            }}
          >
            <Input
              autoComplete="current-password"
              autoFocus
              disabled={unlockSource.isPending}
              onChange={e => setMasterPassword(e.target.value)}
              placeholder={v.sources.masterPasswordPlaceholder}
              type="password"
              value={masterPassword}
            />
            {unlockError && <p className="text-xs text-destructive">{unlockError}</p>}
            <DialogFooter>
              <Button onClick={closeUnlock} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button disabled={unlockSource.isPending || !masterPassword} type="submit">
                {unlockSource.isPending ? v.sources.unlocking : v.sources.unlock}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      {/* Add / Edit dialog */}
      <VaultItemDialog
        editing={editing !== null}
        form={form}
        formError={formError}
        onClose={closeAdd}
        onSubmit={submitAdd}
        open={addOpen}
        pending={editing ? updateMutation.isPending : addMutation.isPending}
        setForm={setForm}
      />

      {/* Delete confirmation */}
      <ConfirmDialog
        confirmLabel={v.deleteConfirm}
        description={pendingDelete ? v.deleteDescription(pendingDelete.label) : undefined}
        destructive
        onClose={() => setPendingDelete(null)}
        onConfirm={async () => {
          if (pendingDelete) {
            await deleteItem(pendingDelete)
          }
        }}
        open={pendingDelete !== null}
        title={v.deleteTitle}
      />
    </>
  )

  return (
    <VaultLayout
      after={after}
      credentialRows={credentialRows}
      dialogs={dialogs}
      itemCount={isPending ? null : items.length}
      offline={gatewayState !== 'open'}
      onAdd={() => openAdd()}
      sourceCount={sourcesPending ? null : externalSources.length}
      sourceRows={sourceRows}
      subpage={subpage}
    />
  )
}

interface VaultItemDialogProps {
  open: boolean
  /** True when editing a saved item: the kind is fixed and secret fields may stay blank. */
  editing: boolean
  form: VaultForm
  setForm: Dispatch<SetStateAction<VaultForm>>
  formError: null | string
  pending: boolean
  onClose: () => void
  onSubmit: () => void
}

/** The Add / Edit credential dialog. Secrets live only in `form` and are never prefilled on edit. */
function VaultItemDialog({
  open,
  editing,
  form,
  setForm,
  formError,
  pending,
  onClose,
  onSubmit
}: VaultItemDialogProps) {
  const { t } = useI18n()
  const v = t.settings.vault
  const idleLabel = editing ? v.editConfirm : v.addConfirm
  const pendingLabel = editing ? v.saving : v.adding

  return (
    <Dialog onOpenChange={next => !next && onClose()} open={open}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{editing ? v.editTitle : v.addTitle}</DialogTitle>
          <DialogDescription>{editing ? v.editDescription : v.addDescription}</DialogDescription>
        </DialogHeader>

        <form
          className="grid gap-4"
          onSubmit={e => {
            e.preventDefault()
            onSubmit()
          }}
        >
          <div className="grid items-start gap-4 sm:grid-cols-2">
            <Field htmlFor="vault-kind" label={v.kindField}>
              <Select
                disabled={editing}
                onValueChange={value => setForm(f => ({ ...f, kind: value as VaultKind }))}
                value={form.kind}
              >
                <SelectTrigger className={CONTROL_TEXT} id="vault-kind">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {VAULT_KINDS.map(kind => (
                    <SelectItem key={kind} value={kind}>
                      {v.kinds[kind]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field htmlFor="vault-label" label={v.labelField}>
              <Input
                autoFocus
                id="vault-label"
                onChange={e => setForm(f => ({ ...f, label: e.target.value }))}
                placeholder={v.labelPlaceholder}
                value={form.label}
              />
            </Field>
          </div>

          <Field htmlFor="vault-origin" label={v.originField}>
            <Input
              id="vault-origin"
              inputMode="url"
              onChange={e => setForm(f => ({ ...f, origin: e.target.value }))}
              placeholder={form.kind === 'login' ? v.originPlaceholder : v.originPlaceholderCheckout}
              value={form.origin}
            />
          </Field>

          {form.kind === 'login' && (
            <>
              <div className="grid items-start gap-4 sm:grid-cols-2">
                <Field htmlFor="vault-id-type" label={v.identifierTypeField}>
                  <Select
                    onValueChange={value => setForm(f => ({ ...f, identifierType: value as IdentifierType }))}
                    value={form.identifierType}
                  >
                    <SelectTrigger className={CONTROL_TEXT} id="vault-id-type">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {IDENTIFIER_TYPES.map(type => (
                        <SelectItem key={type} value={type}>
                          {v.identifierTypes[type]}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Field>
                <Field htmlFor="vault-identifier" label={v.identifierField}>
                  <Input
                    autoComplete="off"
                    id="vault-identifier"
                    onChange={e => setForm(f => ({ ...f, identifier: e.target.value }))}
                    value={form.identifier}
                  />
                </Field>
              </div>
              <Field htmlFor="vault-password" label={v.passwordField}>
                <Input
                  autoComplete="new-password"
                  id="vault-password"
                  onChange={e => setForm(f => ({ ...f, password: e.target.value }))}
                  placeholder={editing ? v.keepSecretPlaceholder : undefined}
                  type="password"
                  value={form.password}
                />
              </Field>
              <Field htmlFor="vault-otp" label={v.otpField} optional optionalLabel={v.optional}>
                <Input
                  autoComplete="off"
                  id="vault-otp"
                  onChange={e => setForm(f => ({ ...f, otpSecret: e.target.value }))}
                  placeholder={editing ? v.keepSecretPlaceholder : v.otpPlaceholder}
                  type="password"
                  value={form.otpSecret}
                />
                <p className="text-xs text-muted-foreground">{v.otpHint}</p>
              </Field>
            </>
          )}

          {form.kind === 'payment' && (
            <>
              <Field htmlFor="vault-card-number" label={v.cardNumberField}>
                <Input
                  autoComplete="off"
                  id="vault-card-number"
                  inputMode="numeric"
                  onChange={e => setForm(f => ({ ...f, cardNumber: e.target.value }))}
                  placeholder={editing ? v.keepSecretPlaceholder : undefined}
                  type="password"
                  value={form.cardNumber}
                />
              </Field>
              <Field htmlFor="vault-card-name" label={v.cardNameField}>
                <Input
                  autoComplete="off"
                  id="vault-card-name"
                  onChange={e => setForm(f => ({ ...f, cardName: e.target.value }))}
                  value={form.cardName}
                />
              </Field>
              <div className="grid items-start gap-4 sm:grid-cols-4">
                <Field htmlFor="vault-exp-month" label={v.expMonthField}>
                  <Input
                    id="vault-exp-month"
                    inputMode="numeric"
                    maxLength={2}
                    onChange={e => setForm(f => ({ ...f, expMonth: e.target.value }))}
                    placeholder="MM"
                    value={form.expMonth}
                  />
                </Field>
                <Field htmlFor="vault-exp-year" label={v.expYearField}>
                  <Input
                    id="vault-exp-year"
                    inputMode="numeric"
                    maxLength={4}
                    onChange={e => setForm(f => ({ ...f, expYear: e.target.value }))}
                    placeholder="YYYY"
                    value={form.expYear}
                  />
                </Field>
                <Field htmlFor="vault-cvc" label={v.cvcField}>
                  <Input
                    autoComplete="off"
                    id="vault-cvc"
                    inputMode="numeric"
                    maxLength={4}
                    onChange={e => setForm(f => ({ ...f, cvc: e.target.value }))}
                    placeholder={editing ? v.keepSecretPlaceholder : undefined}
                    type="password"
                    value={form.cvc}
                  />
                </Field>
                <Field htmlFor="vault-postal" label={v.postalField}>
                  <Input
                    id="vault-postal"
                    onChange={e => setForm(f => ({ ...f, postal: e.target.value }))}
                    value={form.postal}
                  />
                </Field>
              </div>
            </>
          )}

          {form.kind === 'address' && (
            <>
              <Field htmlFor="vault-line1" label={v.addressLine1Field}>
                <Input
                  id="vault-line1"
                  onChange={e => setForm(f => ({ ...f, line1: e.target.value }))}
                  value={form.line1}
                />
              </Field>
              <Field htmlFor="vault-line2" label={v.addressLine2Field} optional optionalLabel={v.optional}>
                <Input
                  id="vault-line2"
                  onChange={e => setForm(f => ({ ...f, line2: e.target.value }))}
                  value={form.line2}
                />
              </Field>
              <div className="grid items-start gap-4 sm:grid-cols-2">
                <Field htmlFor="vault-city" label={v.cityField}>
                  <Input
                    id="vault-city"
                    onChange={e => setForm(f => ({ ...f, city: e.target.value }))}
                    value={form.city}
                  />
                </Field>
                <Field htmlFor="vault-state" label={v.stateField} optional optionalLabel={v.optional}>
                  <Input
                    id="vault-state"
                    onChange={e => setForm(f => ({ ...f, state: e.target.value }))}
                    value={form.state}
                  />
                </Field>
              </div>
              <div className="grid items-start gap-4 sm:grid-cols-2">
                <Field htmlFor="vault-address-postal" label={v.postalField}>
                  <Input
                    id="vault-address-postal"
                    onChange={e => setForm(f => ({ ...f, postal: e.target.value }))}
                    value={form.postal}
                  />
                </Field>
                <Field htmlFor="vault-country" label={v.countryField}>
                  <Input
                    id="vault-country"
                    onChange={e => setForm(f => ({ ...f, country: e.target.value }))}
                    value={form.country}
                  />
                </Field>
              </div>
            </>
          )}

          {formError && <p className="text-xs text-destructive">{formError}</p>}

          <DialogFooter>
            <Button onClick={onClose} size="sm" type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={pending} size="sm" type="submit">
              {pending ? pendingLabel : idleLabel}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
