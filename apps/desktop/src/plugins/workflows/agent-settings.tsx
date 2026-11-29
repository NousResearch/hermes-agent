import { useQuery } from '@hermes/plugin-sdk'
import type { ModelOptionsResult } from '@hermes/shared'

import { hermesApi, profileScoped } from '@/api/client'

import type { StepConfig } from './model'

interface AgentSettingsProps {
  config: StepConfig
  change: (config: StepConfig) => void
  connection: string
  owner: string
}

/** Fetch the model catalog for the target profile and apply a session-only selection. */
export function AgentSettings({ config, change, connection, owner }: AgentSettingsProps) {
  const target = config.profile || owner
  const profiles = useQuery<{ profiles: { name: string }[] }>({
    queryKey: ['workflows', connection, owner, 'agent-profiles'],
    queryFn: () => hermesApi({ ...profileScoped(owner), connectionId: connection, path: '/api/profiles' }),
    staleTime: 30_000
  })
  const catalog = useQuery<ModelOptionsResult>({
    queryKey: ['workflows', connection, target, 'agent-models'],
    queryFn: () => hermesApi({ ...profileScoped(target), connectionId: connection,
      path: `/api/model/options?explicit_only=1&profile=${encodeURIComponent(target)}` }),
    staleTime: 60_000
  })
  const names = [...new Set([owner, target, ...(profiles.data?.profiles ?? []).map(profile => profile.name)])].sort()
  const current = config.model && config.provider ? JSON.stringify([config.provider, config.model]) : ''
  const groups = catalog.data?.providers ?? []
  const listed = groups.some(group => group.models?.some(model => JSON.stringify([group.slug, model]) === current))

  return <>
    <label>Hermes profile
      <select value={target} onChange={event => change({ ...config, profile: event.target.value, model: undefined, provider: undefined })}>
        {names.map(name => <option key={name} value={name}>{name}</option>)}
      </select>
    </label>
    <label>Model
      <select value={current} onChange={event => {
        const [provider, model] = event.target.value ? JSON.parse(event.target.value) as [string, string] : []
        change({ ...config, model, provider })
      }}>
        <option value="">Use profile default</option>
        {current && !listed && <option value={current}>{config.model} · {config.provider}</option>}
        {groups.filter(group => group.models?.length).map(group => <optgroup label={group.name} key={group.slug}>
          {group.models?.map(model => <option key={model} value={JSON.stringify([group.slug, model])}>{model}</option>)}
        </optgroup>)}
      </select>
    </label>
    {catalog.isPending && <small role="status">Loading models…</small>}
    {catalog.error && <p role="alert">{catalog.error.message}</p>}
    <label>Prompt
      <textarea className="workflows-agent-prompt" rows={12} value={config.prompt ?? ''}
        onChange={event => change({ ...config, prompt: event.target.value })} />
    </label>
  </>
}
