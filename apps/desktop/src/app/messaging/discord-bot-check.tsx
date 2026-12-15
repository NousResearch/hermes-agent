import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { ErrorBanner } from '@/components/ui/error-state'
import {
  checkDiscordBot,
  type DiscordBotCheckResponse,
  type MessagingPlatformInfo,
  type ProfileScope,
  profileScopeKey
} from '@/hermes'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { ExternalLink } from '@/lib/icons'

import { routerErrorText } from './router-error-text'

// A new or cleared token remounts the check, so a result never outlives the bot it describes.
export function discordCheckKey(platform: MessagingPlatformInfo, scopeProfile: ProfileScope | undefined): string {
  const token = platform.env_vars.find(field => field.key === 'DISCORD_BOT_TOKEN')

  return `${profileScopeKey(scopeProfile)}:${token?.is_set ? (token.redacted_value ?? 'set') : ''}`
}

export interface DiscordBotCheckProps {
  platform: MessagingPlatformInfo
  scopeProfile: ProfileScope | undefined
}

export function DiscordBotCheck({ platform, scopeProfile }: DiscordBotCheckProps) {
  const { t } = useI18n()
  const q = t.messaging.discordCheck
  const [result, setResult] = useState<DiscordBotCheckResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const tokenSaved = platform.env_vars.some(field => field.key === 'DISCORD_BOT_TOKEN' && field.is_set)

  const check = async () => {
    setBusy(true)
    setError('')
    setResult(null)

    try {
      setResult(await checkDiscordBot(scopeProfile))
    } catch (checkError) {
      setError(routerErrorText(checkError))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="grid gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button disabled={busy || !tokenSaved} onClick={() => void check()} size="sm">
          {busy ? q.checking : result ? q.checkAgain : q.checkBot}
        </Button>
        {!tokenSaved && <p className="text-xs text-muted-foreground">{q.saveFirst}</p>}
      </div>
      {error && <ErrorBanner>{error}</ErrorBanner>}
      {result && (
        <div className="grid gap-3 text-sm">
          <p className="font-medium">{result.bot_name}</p>
          {result.message_content ? (
            <p className="text-muted-foreground">{q.intentOn}</p>
          ) : (
            <ErrorBanner>
              <p>{q.intentOff}</p>
              <Button onClick={() => openExternalLink(result.bot_settings_url)} size="sm" variant="secondary">
                <ExternalLink />
                {q.openSettings}
              </Button>
            </ErrorBanner>
          )}
          {!result.server_members && <p className="text-muted-foreground">{q.membersOptional}</p>}
          {result.server_count === 0 && <p className="text-muted-foreground">{q.noServers}</p>}
          <div>
            <Button onClick={() => openExternalLink(result.invite_url)} size="sm" variant="secondary">
              <ExternalLink />
              {q.addToServer}
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}
