import { useMemo } from 'react'

import { KeyField } from '@/app/settings/credential-key-ui'
import { useEnvCredentials } from '@/app/settings/env-credentials'
import { SettingsOwnerContext } from '@/app/settings/profile-scope'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

import type { AppPackOwner } from './app-pack-install'

interface CredentialProps {
  owner: AppPackOwner
  names: readonly string[]
  busy: boolean
  onDone: () => void
  onSaved?: () => Promise<void> | void
}

// Use the same masked fields and credential store as Settings. Never pass the draft to Market,
// a plugin or a chat. Leave already-set keys alone, even when another window just set one.
function Fields({ names, busy, onDone, onSaved }: Omit<CredentialProps, 'owner'>) {
  const { t } = useI18n()
  const { vars, rowProps } = useEnvCredentials(undefined, { onCredentialsChanged: onSaved })
  return (
    <fieldset className="app-pack-review" disabled={busy || rowProps.saving !== null}>
      {vars === null && <p role="status">{t.common.loading}</p>}
      {vars &&
        names.map(name => {
          const info = Object.hasOwn(vars, name) ? vars[name] : undefined
          return (
            <div key={name}>
              <code>{name}</code>
              {info?.is_set ? (
                <span> · {t.common.done}</span>
              ) : (
                <KeyField
                  expanded
                  info={{
                    advanced: false,
                    category: 'custom',
                    description: '',
                    tools: [],
                    url: null,
                    is_set: false,
                    is_password: true,
                    redacted_value: null
                  }}
                  placeholder={name}
                  removeControl={false}
                  rowProps={rowProps}
                  varKey={name}
                />
              )}
            </div>
          )
        })}
      <Button onClick={onDone} size="sm" variant="outline">
        {t.common.done}
      </Button>
    </fieldset>
  )
}

export function AppPackCredentials({ owner: { connectionId, profile }, ...props }: CredentialProps) {
  const scope = useMemo(() => ({ connectionId, profile }), [connectionId, profile])
  return (
    <SettingsOwnerContext.Provider value={scope}>
      <Fields key={JSON.stringify([connectionId, profile])} {...props} />
    </SettingsOwnerContext.Provider>
  )
}
