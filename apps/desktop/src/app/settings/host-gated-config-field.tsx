import type { ComponentType } from 'react'

import { getTerminalBackends, type ProfileScope } from '@/hermes'
import type { TerminalBackendInfo } from '@/types/hermes'

import { useHostScopedQuery } from '../hooks/use-host-support'

import { BrowserRealProfilePanel } from './browser-real-profile-panel'
import { ConfigField, type ConfigFieldProps } from './config-field'

type HostGatedFieldProps = ConfigFieldProps & {
  /** Saves dotted keys through the page's own draft (`ownedConfigWrites().runOwnedSave`). */
  onOwnedSave?: (owned: Record<string, unknown>) => Promise<unknown>
  profile?: ProfileScope
}

/** Backends to show dimmed: the ones whose probe says they cannot run on that machine. The current
 *  value is never one of them, so a user already on it can still read and change the field. */
export function blockedTerminalBackends(
  backends: readonly TerminalBackendInfo[],
  current: string
): TerminalBackendInfo[] {
  return backends.filter(backend => backend.status === 'unavailable' && backend.name !== current)
}

/** `browser.use_real_profile`: the Capabilities panel itself, so both pages offer the browser and
 *  profile choice and explain an unusable machine the same way. Its keys are saved through the page's
 *  draft, whose next save would otherwise put its older copy of them back on screen. */
function RealProfileField({ onOwnedSave, profile }: HostGatedFieldProps) {
  const save =
    onOwnedSave &&
    ((patch: Record<string, unknown>) =>
      onOwnedSave(Object.fromEntries(Object.entries(patch).map(([key, value]) => [`browser.${key}`, value]))))

  return <BrowserRealProfilePanel profile={profile} save={save} />
}

/** `terminal.backend`: the same probes as the Capabilities backend picker, so a backend that cannot
 *  run on that machine (Docker inside a container with no engine) is dimmed, with its reason. */
function TerminalBackendField({ onOwnedSave: _onOwnedSave, profile, ...props }: HostGatedFieldProps) {
  const { data } = useHostScopedQuery('terminal-backends', profile, getTerminalBackends, { staleTime: 30_000 })

  const current = String(props.value ?? '')
  const backends = data?.backends ?? []
  const blocked = blockedTerminalBackends(backends, current)
  const options = props.enumOptions ?? (props.schema.options ?? []).map(String)

  return (
    <ConfigField
      {...props}
      descriptionExtra={
        blocked.length > 0 ? (
          <span className="grid gap-0.5">
            {blocked.map(backend => (
              <span key={backend.name}>
                {backend.label}: {backend.detail}
              </span>
            ))}
          </span>
        ) : (
          props.descriptionExtra
        )
      }
      disabledOptions={blocked.map(backend => backend.name)}
      enumOptions={current && !options.includes(current) ? [...options, current] : options}
      optionLabels={props.optionLabels ?? Object.fromEntries(backends.map(backend => [backend.name, backend.label]))}
    />
  )
}

const HOST_GATED_FIELDS: Record<string, ComponentType<HostGatedFieldProps>> = {
  'browser.use_real_profile': RealProfileField,
  'terminal.backend': TerminalBackendField
}

/** A config row whose control depends on what the machine running Hermes can do; every other key
 *  renders the plain ConfigField. */
export function HostGatedConfigField(props: HostGatedFieldProps) {
  const Field = HOST_GATED_FIELDS[props.schemaKey]

  if (Field) {
    return <Field {...props} />
  }

  const { onOwnedSave: _onOwnedSave, profile: _profile, ...fieldProps } = props

  return <ConfigField {...fieldProps} />
}
