import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { cancelOAuthSession, pollOAuthSession, type ProfileScope, startOAuthLogin } from '@/hermes'
import { Loader2 } from '@/lib/icons'
import { notify } from '@/store/notifications'
import type { ToolProviderStatus } from '@/types/hermes'

/** Credential-bootstrap post_setup keys handled in-app via device-code OAuth
 *  instead of spawning an interactive CLI prompt with stdin=DEVNULL. */
export const POST_SETUP_OAUTH_PROVIDERS: Readonly<Record<string, string>> = {
  openai_codex: 'openai-codex',
  xai_grok: 'xai-oauth',
  xai_oauth: 'xai-oauth'
}

export interface OAuthPendingState {
  provider: string
  userCode?: string
}

export interface ToolsetOAuthCopy {
  nousAuthDoneMessage: string
  nousAuthDoneTitle: string
  nousAuthFailed: string
  nousAuthFailedMessage: string
  nousAuthTryAgain: string
  oauthAuthDoneMessage: string
  oauthAuthDoneTitle: (provider: string) => string
  oauthAuthFailed: (provider: string) => string
}

async function openOAuthUrl(url: string): Promise<void> {
  if (window.hermesDesktop?.openExternal) {
    try {
      await window.hermesDesktop.openExternal(url)
      return
    } catch {
      // Fall through to browser open.
    }
  }

  window.open(url, '_blank', 'noopener,noreferrer')
}

async function pollDeviceCode(opts: {
  deadlineMs: number
  intervalMs: number
  isCurrent: () => boolean
  oauthProvider: string
  profile?: ProfileScope
  sessionId: string
}): Promise<'approved' | 'cancelled' | 'timeout' | { error: string }> {
  while (opts.isCurrent() && Date.now() < opts.deadlineMs) {
    await new Promise(resolve => window.setTimeout(resolve, opts.intervalMs))

    if (!opts.isCurrent()) {
      return 'cancelled'
    }

    const polled = await pollOAuthSession(opts.oauthProvider, opts.sessionId, opts.profile)

    if (!opts.isCurrent()) {
      return 'cancelled'
    }

    if (polled.status === 'approved') {
      return 'approved'
    }

    if (polled.status !== 'pending') {
      return { error: polled.error_message || `Sign-in ${polled.status}` }
    }
  }

  return opts.isCurrent() ? 'timeout' : 'cancelled'
}

function notifyOAuthSuccess(copy: ToolsetOAuthCopy, oauthProvider: string, providerLabel?: string): void {
  const isNous = oauthProvider === 'nous'
  notify({
    kind: 'success',
    title: isNous ? copy.nousAuthDoneTitle : copy.oauthAuthDoneTitle(providerLabel || oauthProvider),
    message: isNous ? copy.nousAuthDoneMessage : copy.oauthAuthDoneMessage
  })
}

function notifyOAuthFailure(
  copy: ToolsetOAuthCopy,
  oauthProvider: string,
  providerLabel: string | undefined,
  detail: string,
  onRetry: () => void
): void {
  const isNous = oauthProvider === 'nous'
  notify({
    kind: 'error',
    title: isNous ? copy.nousAuthFailed : copy.oauthAuthFailed(providerLabel || oauthProvider),
    message: copy.nousAuthFailedMessage,
    detail,
    action: { label: copy.nousAuthTryAgain, onClick: onRetry }
  })
}

/** Owns the device-code OAuth sign-in lifecycle for ToolsetConfigPanel (Nous Portal,
 *  xAI Grok OAuth, OpenAI Codex): start → open verification URL → poll, cancelling
 *  any unfinished backend session on poll error, timeout, re-entry, unmount, or
 *  toolset/profile change. */
export function useToolsetOAuth({
  copy,
  onApproved,
  profile,
  toolset
}: {
  copy: ToolsetOAuthCopy
  onApproved: () => Promise<void>
  profile?: ProfileScope
  toolset: string
}): {
  oauthPending: OAuthPendingState | null
  signInWithOAuth: (oauthProvider: string, providerLabel?: string) => Promise<void>
} {
  const [oauthPending, setOauthPending] = useState<OAuthPendingState | null>(null)
  const activeOAuthRef = useRef<{ generation: number; profile?: ProfileScope; sessionId?: string } | null>(null)
  const oauthGenRef = useRef(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- cleanup ref for an async OAuth poll loop, not an atom mirror
  useEffect(() => {
    return () => {
      oauthGenRef.current += 1
      const prev = activeOAuthRef.current
      activeOAuthRef.current = null
      setOauthPending(null)

      if (prev?.sessionId) {
        void cancelOAuthSession(prev.sessionId, prev.profile).catch(() => undefined)
      }
    }
  }, [toolset, profile])

  const signInWithOAuth = useCallback(
    async (oauthProvider: string, providerLabel?: string): Promise<void> => {
      const prev = activeOAuthRef.current
      const generation = (oauthGenRef.current += 1)
      activeOAuthRef.current = { generation, profile }
      setOauthPending({ provider: oauthProvider })

      if (prev?.sessionId) {
        void cancelOAuthSession(prev.sessionId, prev.profile).catch(() => undefined)
      }

      const isCurrent = () => activeOAuthRef.current?.generation === generation
      const notifyFailed = (detail: string) =>
        notifyOAuthFailure(copy, oauthProvider, providerLabel, detail, () => {
          void signInWithOAuth(oauthProvider, providerLabel)
        })

      let startedSessionId: string | undefined
      let settled = false

      try {
        const start = await startOAuthLogin(oauthProvider, profile)

        if (!isCurrent()) {
          if (start.flow === 'device_code' && start.session_id) {
            void cancelOAuthSession(start.session_id, profile).catch(() => undefined)
          }

          return
        }

        if (start.flow !== 'device_code') {
          notifyFailed(`unexpected flow: ${start.flow}`)

          return
        }

        startedSessionId = start.session_id
        activeOAuthRef.current = { generation, profile, sessionId: startedSessionId }
        setOauthPending({ provider: oauthProvider, ...(start.user_code ? { userCode: start.user_code } : {}) })
        await openOAuthUrl(start.verification_url)

        const outcome = await pollDeviceCode({
          deadlineMs: Date.now() + Math.max(60, start.expires_in || 600) * 1000,
          intervalMs: Math.max(1, start.poll_interval || 5) * 1000,
          isCurrent,
          oauthProvider,
          profile,
          sessionId: startedSessionId
        })

        if (outcome === 'cancelled') {
          settled = true

          return
        }

        if (outcome === 'approved') {
          settled = true
          notifyOAuthSuccess(copy, oauthProvider, providerLabel)
          await onApproved()

          return
        }

        if (outcome === 'timeout') {
          notifyFailed('Sign-in timed out')

          return
        }

        settled = true
        notifyFailed(outcome.error)
      } catch (err) {
        if (isCurrent()) {
          notifyFailed(err instanceof Error ? err.message : String(err))
        }
      } finally {
        if (startedSessionId && !settled) {
          void cancelOAuthSession(startedSessionId, profile).catch(() => undefined)
        }

        if (isCurrent()) {
          activeOAuthRef.current = null
          setOauthPending(null)
        }
      }
    },
    [copy, onApproved, profile]
  )

  return { oauthPending, signInWithOAuth }
}

interface ToolsetPostSetupActionProps {
  fallback: ReactNode
  oauthPending: OAuthPendingState | null
  onSignIn: (oauthProvider: string, providerLabel: string) => void
  postSetupKey: string
  providerName: string
  providerStatus: ToolProviderStatus
  signInLabel: string
}

export function ToolsetPostSetupAction({
  fallback,
  oauthPending,
  onSignIn,
  postSetupKey,
  providerName,
  providerStatus,
  signInLabel
}: ToolsetPostSetupActionProps) {
  const oauthProvider = POST_SETUP_OAUTH_PROVIDERS[postSetupKey]

  if (!oauthProvider) {
    return fallback
  }

  if (providerStatus === 'ready') {
    return null
  }

  const pendingForRow = oauthPending?.provider === oauthProvider
  const userCode = pendingForRow ? oauthPending.userCode : undefined

  return (
    <div className="flex flex-wrap items-center gap-2 rounded-lg bg-background/55 p-2.5">
      <Button disabled={oauthPending !== null} onClick={() => onSignIn(oauthProvider, providerName)} size="sm">
        {pendingForRow && <Loader2 className="size-3.5 animate-spin" />}
        {signInLabel}
      </Button>
      {userCode && (
        <span className="inline-flex items-center gap-1.5 rounded-md bg-background px-2 py-1">
          <code className="font-mono text-xs text-foreground" data-selectable-text="true">
            {userCode}
          </code>
          <CopyButton buttonSize="xs" buttonVariant="text" showLabel={false} text={userCode} />
        </span>
      )}
    </div>
  )
}
