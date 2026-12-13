import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import { getApiRequestConnection, getApiRequestProfile, profileScopeKey } from '@/api/client'
import { providerTitle } from '@/components/onboarding/providers'
import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { listCliLoginAccounts, type ProfileScope, removeCliLoginAccount } from '@/hermes'
import { useI18n } from '@/i18n'
import { Loader2, Plus, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { $activeConnectionId } from '@/store/connections'
import { notifyError } from '@/store/notifications'
import { $desktopOnboarding, startManualProviderOAuth } from '@/store/onboarding'
import { $activeProfile } from '@/store/profile'
import type { CliLoginAccount, OAuthProvider } from '@/types/hermes'

const STATE_TONE: Record<CliLoginAccount['state'], string> = {
  active: 'bg-primary/10 text-primary',
  rate_limited: 'bg-ds-warning/10 text-ds-warning',
  ready: 'bg-(--ui-control-hover-background) text-muted-foreground',
  signed_out: 'bg-destructive/10 text-destructive'
}

// One pool per provider, profile and connection. A re-read cancels the one still out, so only the newest reply
// is ever shown: an older read finishing late can't restore a removed account or hide a new one.
const accountsQueryKey = (providerId: string, profile?: ProfileScope) =>
  [
    'cli-login-accounts',
    providerId,
    profileScopeKey(profile ?? getApiRequestProfile()),
    getApiRequestConnection() ?? 'local'
  ] as const

interface CliLoginAccountsProps {
  /** A provider not connected here: show nothing until its pool holds an account. */
  hideWhenEmpty?: boolean
  profile?: ProfileScope
  provider: OAuthProvider
}

/** The accounts an external CLI provider's pool holds in this profile, each with its state, plus the action that
 *  signs another account in (the app runs the CLI's own login against a fresh sign-in folder). */
export function CliLoginAccounts({ hideWhenEmpty = false, profile, provider }: CliLoginAccountsProps) {
  const { t } = useI18n()
  const c = t.onboarding.cliSignIn
  const title = providerTitle(provider)
  useStore($activeProfile)
  useStore($activeConnectionId)
  const queryClient = useQueryClient()
  const queryKey = accountsQueryKey(provider.id, profile)
  const [removing, setRemoving] = useState<null | string>(null)

  const { data, isError } = useQuery({
    queryKey,
    queryFn: async () => (await listCliLoginAccounts(provider.id, profile)).accounts,
    retry: false,
    staleTime: 0
  })

  const accounts = (!isError && data) || []

  const refresh = () => queryClient.invalidateQueries({ queryKey })

  // The overlay that runs a sign-in owns the change; re-read once it closes.
  useEffect(() => {
    let signingIn = $desktopOnboarding.get().manual

    return $desktopOnboarding.listen(({ manual }) => {
      if (signingIn && !manual) {
        void queryClient.invalidateQueries({ queryKey: ['cli-login-accounts', provider.id] })
      }

      signingIn = manual
    })
  }, [provider.id, queryClient])

  const remove = async (account: CliLoginAccount) => {
    if (
      !(await confirm({
        title: c.remove(account.label),
        description: c.removeDetail,
        confirmLabel: t.common.remove,
        destructive: true
      }))
    ) {
      return
    }

    setRemoving(account.id)

    try {
      await removeCliLoginAccount(provider.id, account.id, profile)
    } catch (error) {
      notifyError(error, c.remove(account.label))
    } finally {
      setRemoving(null)
      void refresh()
    }
  }

  const stateLabel = (account: CliLoginAccount) =>
    ({
      active: c.stateActive,
      ready: c.stateReady,
      signed_out: c.stateSignedOut,
      rate_limited: c.stateRateLimited(
        account.reset_at
          ? new Date(account.reset_at * 1000).toLocaleTimeString([], {
              hour: 'numeric',
              minute: '2-digit'
            })
          : ''
      )
    })[account.state]

  if (hideWhenEmpty && accounts.length === 0) {
    return null
  }

  return (
    <div className="grid gap-1.5 pb-2.5" data-slot="cli-login-accounts">
      {accounts.length > 0 ? (
        <>
          <p className="text-[0.68rem] leading-4 text-muted-foreground/80">
            <span className="font-medium text-muted-foreground">{c.accountsTitle}</span> · {c.accountsIntro}
          </p>
          <ul className="grid gap-1">
            {accounts.map(account => (
              <li
                className="flex min-w-0 items-center gap-2 text-xs"
                data-account-state={account.state}
                data-slot="cli-login-account"
                key={account.id}
              >
                <span className="min-w-0 truncate font-medium text-foreground/85">{account.label}</span>
                <span className={cn('shrink-0 px-1.5 py-0.5 text-[0.65rem] font-medium', STATE_TONE[account.state])}>
                  {stateLabel(account)}
                </span>
                <span className="flex-1" />
                {account.can_sign_in && account.state === 'signed_out' ? (
                  <Button
                    className="text-[0.68rem] leading-4"
                    onClick={() => startManualProviderOAuth(provider.id, profile, account.id)}
                    size="inline"
                    type="button"
                    variant="text"
                  >
                    {c.signInAgain}
                  </Button>
                ) : null}
                <Tip label={c.remove(account.label)}>
                  <Button
                    aria-label={c.remove(account.label)}
                    disabled={removing === account.id}
                    onClick={() => void remove(account)}
                    size="icon-xs"
                    type="button"
                    variant="ghost"
                  >
                    {removing === account.id ? (
                      <Loader2 className="size-3 animate-spin" />
                    ) : (
                      <Trash2 className="size-3" />
                    )}
                  </Button>
                </Tip>
              </li>
            ))}
          </ul>
        </>
      ) : null}
      <Button
        className="justify-self-start text-[0.68rem] leading-4"
        data-slot="cli-login-add-account"
        onClick={() => startManualProviderOAuth(provider.id, profile, 'new')}
        size="inline"
        type="button"
        variant="text"
      >
        <Plus className="size-3" />
        {c.addAccount(title)}
      </Button>
    </div>
  )
}
