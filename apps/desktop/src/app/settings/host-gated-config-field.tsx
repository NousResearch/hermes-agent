import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import type { ComponentType } from 'react'

import { getTerminalBackends, type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { realProfileUnavailableText } from '@/lib/real-profile-unavailable'
import { $activeConnectionId } from '@/store/connections'
import type { TerminalBackendInfo } from '@/types/hermes'

import { useHostSupport } from '../hooks/use-host-support'

import { ConfigField, type ConfigFieldProps } from './config-field'

type HostGatedFieldProps = ConfigFieldProps & { profile?: ProfileScope }

/** Backends to show dimmed: the ones whose probe says they cannot run on that machine. The current
 *  value is never one of them, so a user already on it can still read and change the field. */
export function blockedTerminalBackends(
  backends: readonly TerminalBackendInfo[],
  current: string
): TerminalBackendInfo[] {
  return backends.filter(backend => backend.status === 'unavailable' && backend.name !== current)
}

/** `browser.use_real_profile`: off and explained where Hermes runs with no default Chromium. */
function RealProfileField({ profile, ...props }: HostGatedFieldProps) {
  const { t } = useI18n()
  const support = useHostSupport(profile)
  const unsupported = !support.realBrowserProfile && !props.value

  return (
    <ConfigField
      {...props}
      descriptionOverride={
        unsupported
          ? realProfileUnavailableText(t.settings.toolsets.browserRealProfile, support.realBrowserProfileBlocker)
          : props.descriptionOverride
      }
      disabled={unsupported}
    />
  )
}

/** `terminal.backend`: the same probes as the Capabilities backend picker, so a backend that cannot
 *  run on that machine (Docker inside a container with no engine) is dimmed, with its reason. */
function TerminalBackendField({ profile, ...props }: HostGatedFieldProps) {
  const connectionId = useStore($activeConnectionId)

  const { data } = useQuery({
    queryKey: ['terminal-backends', connectionId ?? '', profileScopeKey(profile)],
    queryFn: () => getTerminalBackends(profile),
    staleTime: 30_000
  })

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

  const { profile: _profile, ...fieldProps } = props

  return <ConfigField {...fieldProps} />
}
