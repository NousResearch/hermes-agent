import { useEffect, useState } from 'react'

import { capabilityScoped, type ProfileScope, profileScopeKey } from '@/api/client'

import { Button } from './ui/button'

type Row = { id: string; label: string; selected: boolean; kind: string }
type Accounts = { accounts: Row[]; pinned: boolean; keys: boolean }
type Props = { provider: string; profile?: ProfileScope; addLogin?: () => void }

export function ProviderAccounts(props: Props) {
  return <AccountForm key={`${profileScopeKey(props.profile)}:${props.provider}`} {...props} />
}

function useAccounts({ provider, profile }: Props) {
  const [data, setData] = useState<Accounts>()
  const [mode, setMode] = useState<'add' | 'rename' | null>(null)
  const [error, setError] = useState(false)
  const [busy, setBusy] = useState(false)
  const [revision, refresh] = useState(0)
  const scope = capabilityScoped(profile)
  const path = `/api/credentials/accounts/${encodeURIComponent(provider)}`
  const { connectionId, profile: owner, authHost } = scope
  useEffect(() => {
    let alive = true
    async function load() {
      try {
        const result = await window.hermesDesktop.api<Accounts>({ ...{ connectionId, profile: owner, authHost }, path })
        if (alive && Array.isArray(result?.accounts)) {
          setData(result)
        }
      } catch {
        if (alive) {
          setError(true)
        }
      } finally {
        if (alive) {
          setBusy(false)
        }
      }
    }
    void load()
    return () => {
      alive = false
    }
  }, [connectionId, owner, authHost, path, revision])

  async function save(body: Record<string, string>) {
    setBusy(true)
    setError(false)
    try {
      await window.hermesDesktop.api({
        ...scope,
        path: body.api_key ? '/api/credentials/pool' : path,
        method: 'POST',
        body
      })
      setMode(null)
      refresh(n => n + 1)
    } catch {
      setBusy(false)
      setError(true)
    }
  }
  return { data, mode, setMode, busy, error, save }
}

function visible(data: Accounts | undefined, add?: () => void): data is Accounts {
  return !!data && !!(data.accounts.length || data.pinned || data.keys || add)
}

function AccountForm(props: Props) {
  const { provider, addLogin } = props
  const { data, mode, setMode, busy, error, save } = useAccounts(props)
  if (!visible(data, addLogin)) {
    return null
  }
  const selected = data.accounts.find(row => row.selected)
  const missing = data.pinned && !selected
  const field = 'min-w-0 rounded-md border border-border bg-background px-2 py-1 text-xs text-foreground'
  return (
    <div className="space-y-2 px-4 py-2 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex min-w-0 flex-1 items-center gap-2">
          {provider} account
          <select
            className={field + ' flex-1'}
            disabled={busy || !!mode}
            onChange={e => void save({ account: e.target.value })}
            value={selected?.id ?? (missing ? '' : 'auto')}
          >
            {missing && (
              <option disabled value="">
                Unavailable
              </option>
            )}
            <option value="auto">Auto</option>
            {data.accounts.map(row => (
              <option key={row.id} value={row.id}>
                {row.label} · {row.id}
              </option>
            ))}
          </select>
        </label>
        {!mode && selected && (
          <Button disabled={busy} onClick={() => setMode('rename')} size="sm" variant="ghost">
            Rename
          </Button>
        )}
        {!mode && data.keys && (
          <Button disabled={busy} onClick={() => setMode('add')} size="sm" variant="outline">
            Add key
          </Button>
        )}
        {!mode && addLogin && (
          <Button disabled={busy} onClick={addLogin} size="sm" variant="outline">
            Add login
          </Button>
        )}
      </div>
      {mode && (
        <form
          className="flex flex-wrap gap-2"
          onSubmit={event => {
            event.preventDefault()
            const form = new FormData(event.currentTarget)
            const label = String(form.get('label')).trim()
            const key = String(form.get('key') ?? '').trim()
            if (!label || (mode === 'add' && !key)) {
              return
            }
            if (mode === 'add') {
              void save({ provider, label, api_key: key })
            } else if (selected) {
              void save({ account: selected.id, label })
            }
          }}
        >
          <input
            aria-label="Account name"
            className={field}
            defaultValue={mode === 'rename' ? selected?.label : ''}
            name="label"
            placeholder="Account name"
            required
          />
          {mode === 'add' && (
            <input
              aria-label="API key"
              autoComplete="off"
              className={field}
              name="key"
              placeholder="API key"
              required
              type="password"
            />
          )}
          <Button disabled={busy} size="sm" type="submit">
            Save
          </Button>
          <Button disabled={busy} onClick={() => setMode(null)} size="sm" type="button" variant="ghost">
            Cancel
          </Button>
        </form>
      )}
      {error ? (
        <p role="alert">Could not update accounts. Check the name and reload.</p>
      ) : (
        <p className="text-muted-foreground">Profile default for new sessions. Auto uses the provider pool.</p>
      )}
    </div>
  )
}
