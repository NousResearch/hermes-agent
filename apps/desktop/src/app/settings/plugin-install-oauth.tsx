import type { McpServerSummary } from '@hermes/shared'
import { useEffect, useRef, useState } from 'react'

import type { ProfileScope } from '@/api/client'
import { invalidatePluginProbe, pluginServersQueryKey } from '@/app/capabilities/connectors/data/keys'
import { connectorOwner, listMcpServers, reloadPluginServers } from '@/app/capabilities/connectors/data/rpc'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { completeMcpOAuth } from '@/lib/mcp-oauth-host'
import { queryClient } from '@/lib/query-client'
import type { AgentPluginLiveServer } from '@/store/agent-plugins'
import { notify, notifyError } from '@/store/notifications'

export interface PluginSignIn {
  name: string
  plugin: string
  scope: ProfileScope
  url: URL
}

function ownedServer(servers: McpServerSummary[], scope: ProfileScope, plugin: string, name: string) {
  const server = servers.find(row => row.name === name)
  if (
    !server?.enabled ||
    server.source !== 'plugin' ||
    server.plugin !== plugin ||
    server.transport !== 'http' ||
    (server.auth && server.auth !== 'oauth') ||
    server.oauth_tokens_present ||
    !server.url ||
    !URL.canParse(server.url)
  ) {
    return
  }

  const url = new URL(server.url)
  if (url.protocol === 'https:' && !url.username && !url.password) {
    return { name, plugin, scope, url }
  }
}

// Portable servers can declare only a URL. The live install reports their first
// OAuth challenge as a transport error. Never take an authorization URL from it.
export async function pluginSignIns(profile: string, plugin: string, failed: AgentPluginLiveServer[]) {
  const challenges = failed.filter(server =>
    /\bHTTP 401\b.*\bOAuth (?:authorization|authentication) (?:is )?required\b/i.test(server.error ?? '')
  )
  if (!challenges.length) {
    return []
  }

  const scope = connectorOwner(profile)
  // Older gateways may lack server inventory. Keep the original warnings there.
  const inventory = await listMcpServers(scope).catch(() => undefined)
  if (!inventory) {
    return []
  }

  return challenges.flatMap(({ name }) => ownedServer(inventory.servers, scope, plugin, name) ?? [])
}

export function PluginSignInDialog({
  entries,
  onDone,
  profileLabel
}: {
  entries: PluginSignIn[]
  onDone: () => void
  profileLabel: string
}) {
  const { t } = useI18n()
  const m = t.settings.mcp
  const [index, setIndex] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const pending = useRef<AbortController | null>(null)
  const { name, scope, plugin, url } = entries[index]

  useEffect(() => () => pending.current?.abort(), [])

  function done() {
    pending.current?.abort()
    onDone()
  }

  async function authenticate() {
    if (pending.current) {
      return
    }
    const controller = new AbortController()
    pending.current = controller
    const cancelled = () => controller.signal.aborted
    setBusy(true)
    setError('')
    try {
      // A manual entry with the same name may have replaced the plugin since installation.
      const { servers } = await listMcpServers(scope)
      const current = ownedServer(servers, scope, plugin, name)
      if (cancelled()) {
        return
      }
      if (current?.url.href !== url.href) {
        setError(t.connectorsPage.tools.unavailableLine)
        return
      }
      const flow = await completeMcpOAuth({ serverName: name, profile: scope, cancelled })
      if (cancelled()) {
        return
      }
      notify({
        kind: 'success',
        title: m.authenticatedTitle,
        message: m.authenticatedMessage(name, flow.tools?.length ?? 0)
      })
      try {
        const result = await reloadPluginServers(scope)
        if (result.status !== 'reloaded' || result.unavailable?.includes(name)) {
          notify({ kind: 'warning', message: m.reloadFailed })
        }
      } catch (cause) {
        notifyError(cause, m.reloadFailed)
      }
      invalidatePluginProbe(scope, name)
      void queryClient.invalidateQueries({ queryKey: pluginServersQueryKey(scope) })
      if (cancelled()) {
        return
      }
      if (index + 1 < entries.length) {
        setIndex(index + 1)
      } else {
        done()
      }
    } catch (cause) {
      if (!cancelled()) {
        setError(cause instanceof Error ? cause.message : String(cause))
      }
    } finally {
      pending.current = null
      if (!cancelled()) {
        setBusy(false)
      }
    }
  }

  return (
    <Dialog
      onOpenChange={open => {
        if (!open) {
          done()
        }
      }}
      open
    >
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{t.connectorsPage.tools.needsAuthTitle(name)}</DialogTitle>
          <DialogDescription>
            {profileLabel} · {url.origin}
          </DialogDescription>
        </DialogHeader>
        {error && (
          <p className="text-sm text-destructive" role="alert">
            {error}
          </p>
        )}
        <DialogFooter>
          <Button onClick={done} variant="outline">
            {busy ? t.common.cancel : t.common.skip}
          </Button>
          <Button disabled={busy} onClick={() => void authenticate()}>
            {busy && <Loader2 className="animate-spin" />}
            {m.authenticate}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
