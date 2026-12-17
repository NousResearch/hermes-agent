import { useEffect, useState } from 'react'
import { capabilityScoped, profileScopeKey, type ProfileScope } from '@/api/client'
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
        if (alive && Array.isArray(result?.accounts)) setData(result)
      } catch {
        if (alive) setError(true)
      } finally {
        if (alive) setBusy(false)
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
  if (!visible(data, addLogin)) return null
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
            value={selected?.id ?? (missing ? '' : 'auto')}
            onChange={e => void save({ account: e.target.value })}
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
          <Button size="sm" variant="ghost" disabled={busy} onClick={() => setMode('rename')}>
            Rename
          </Button>
        )}
        {!mode && data.keys && (
          <Button size="sm" variant="outline" disabled={busy} onClick={() => setMode('add')}>
            Add key
          </Button>
        )}
        {!mode && addLogin && (
          <Button size="sm" variant="outline" disabled={busy} onClick={addLogin}>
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
            if (!label || (mode === 'add' && !key)) return
            if (mode === 'add') void save({ provider, label, api_key: key })
            else if (selected) void save({ account: selected.id, label })
          }}
        >
          <input
            required
            className={field}
            name="label"
            aria-label="Account name"
            placeholder="Account name"
            defaultValue={mode === 'rename' ? selected?.label : ''}
          />
          {mode === 'add' && (
            <input
              required
              className={field}
              name="key"
              type="password"
              autoComplete="off"
              aria-label="API key"
              placeholder="API key"
            />
          )}
          <Button size="sm" disabled={busy} type="submit">
            Save
          </Button>
          <Button size="sm" disabled={busy} type="button" variant="ghost" onClick={() => setMode(null)}>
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
