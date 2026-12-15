/**
 * DEV SERVERS: the browser bar's control for the folder's own dev servers.
 *
 * Lists the launch commands the project files name and the servers this
 * checkout started, each on the lane's own port. A command runs only after the
 * user approved that exact command and folder (remembered per repository by
 * the backend), and Stop acts only on servers started here. The open popover
 * polls while a server is starting so readiness and failures show without a
 * click. Rows, a pending approval and action results belong to the connection,
 * profile and folder they were read for: a late reply for another one is
 * dropped, and the actions show only once the current one's list arrived.
 */

import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $currentCwd } from '@/store/session'

import {
  idleRecipes,
  listPreviewServers,
  type PreviewRecipeRow,
  type PreviewServerRow,
  type PreviewServersSnapshot,
  restartPreviewServer,
  startPreviewServer,
  stopPreviewServers
} from './preview-servers'

const POLL_MS = 1200
const LOG_LINES = 8

interface PreviewServersButtonProps {
  /** Show a server's address in this tab. */
  onNavigate: (url: string) => void
  /** The bar's trigger chrome (Portal or classic glyph geometry). */
  triggerClassName?: string
}

interface PendingApproval {
  recipe: PreviewRecipeRow
  scope: string
  serverId?: string
}

interface ScopedSnapshot {
  cwd: string
  data: PreviewServersSnapshot
  scope: string
}

export function PreviewServersButton({ onNavigate, triggerClassName }: PreviewServersButtonProps) {
  const { t } = useI18n()
  const copy = t.preview.web.servers
  const cwd = useStore($currentCwd)
  const connection = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  // Whose servers the popover is about: a reply or approval for another scope is never shown.
  const scope = JSON.stringify([connection, profile || 'default', cwd])
  const scopeRef = useRef(scope)
  scopeRef.current = scope
  const [open, setOpen] = useState(false)
  const [shown, setShown] = useState<null | ScopedSnapshot>(null)
  const [error, setError] = useState('')
  // The recipe awaiting approval, and the server to restart once approved (a withdrawn approval).
  const [pending, setAsking] = useState<null | PendingApproval>(null)
  const [busy, setBusy] = useState(false)
  const snapshot = shown?.scope === scope ? shown.data : null
  const asking = pending?.scope === scope ? pending : null
  // Actions name the folder of the rows on screen, never one the chat moved to since.
  const target = shown?.scope === scope ? shown.cwd : ''

  const refresh = useCallback(async () => {
    if (!cwd) {
      return
    }

    const asked = scope

    try {
      const data = await listPreviewServers(cwd)

      if (scopeRef.current === asked) {
        setShown({ cwd, data, scope: asked })
        setError('')
      }
    } catch (err) {
      if (scopeRef.current === asked) {
        setError(copy.loadFailed(err instanceof Error ? err.message : String(err)))
      }
    }
  }, [copy, cwd, scope])

  useEffect(() => {
    setError('')
  }, [scope])

  useEffect(() => {
    if (!open) {
      setAsking(null)

      return
    }

    void refresh()
    const timer = window.setInterval(() => void refresh(), POLL_MS)

    return () => window.clearInterval(timer)
  }, [open, refresh])

  const act = useCallback(
    async (work: (folder: string, owner: string) => Promise<unknown>) => {
      const folder = target
      const owner = scope

      if (!folder) {
        return
      }

      setBusy(true)

      try {
        await work(folder, owner)
        await refresh()
      } catch (err) {
        if (scopeRef.current === owner) {
          setError(err instanceof Error ? err.message : String(err))
        }
      } finally {
        setBusy(false)
      }
    },
    [refresh, scope, target]
  )

  const run = (recipe: PreviewRecipeRow, approve: boolean) =>
    act(async (folder, owner) => {
      const result = await startPreviewServer(folder, recipe.id, approve)

      setAsking(result.approval_required && result.recipe ? { recipe: result.recipe, scope: owner } : null)
    })

  const restart = (serverId: string) =>
    act(async (folder, owner) => {
      const result = await restartPreviewServer(folder, serverId)

      setAsking(result.approval_required && result.recipe ? { recipe: result.recipe, scope: owner, serverId } : null)
    })

  // One call: approving a server's command relaunches that same server, never a second copy.
  const approve = ({ recipe, serverId }: PendingApproval) =>
    act(async folder => {
      await (serverId ? restartPreviewServer(folder, serverId, true) : startPreviewServer(folder, recipe.id, true))
      setAsking(null)
    })

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <Tip label={copy.button} placement="toolbar">
        <PopoverTrigger asChild>
          <Button
            aria-label={copy.button}
            className={triggerClassName}
            data-slot="preview-servers-trigger"
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon name="server-process" size="0.8125rem" />
          </Button>
        </PopoverTrigger>
      </Tip>
      <PopoverContent
        align="end"
        className="w-96 p-0"
        data-slot="preview-servers"
        // Escape closes this popover only: through the React tree it would also reach the Browser
        // pane, where Escape means Back.
        onKeyDown={event => event.key === 'Escape' && event.stopPropagation()}
        sideOffset={6}
      >
        <div className="border-b border-border/60 px-3 py-2">
          <div className="text-xs font-semibold">{copy.title}</div>
          {snapshot ? (
            <div className="mt-0.5 font-mono text-[0.6875rem] text-muted-foreground" data-slot="preview-servers-lane">
              {copy.lane(snapshot.lane)}
            </div>
          ) : null}
          <p className="mt-1 text-[0.6875rem] leading-snug text-muted-foreground">{copy.notSandbox}</p>
        </div>
        <div className="max-h-96 overflow-y-auto px-1 py-1">
          {!cwd ? <Empty text={copy.noFolder} /> : null}
          {error ? (
            <p className="px-2 py-1 text-[0.6875rem] text-destructive" role="alert">
              {error}
            </p>
          ) : null}
          {asking ? (
            <ApprovalCard
              busy={busy}
              onApprove={() => void approve(asking)}
              onCancel={() => setAsking(null)}
              recipe={asking.recipe}
            />
          ) : null}
          {snapshot?.servers.map(server => (
            <ServerRow
              busy={busy}
              key={server.id}
              onOpen={() => {
                onNavigate(server.url)
                setOpen(false)
              }}
              onRestart={() => void restart(server.id)}
              onStop={() => void act(folder => stopPreviewServers(folder, server.id))}
              server={server}
            />
          ))}
          {snapshot && !asking
            ? idleRecipes(snapshot).map(recipe => (
                <RecipeRow busy={busy} key={recipe.id} onRun={() => void run(recipe, false)} recipe={recipe} />
              ))
            : null}
          {snapshot && !snapshot.recipes.length && !snapshot.servers.length ? <Empty text={copy.noCommands} /> : null}
        </div>
        {snapshot?.servers.length ? (
          <div className="flex justify-end border-t border-border/60 px-2 py-1.5">
            <Button
              data-slot="preview-servers-stop-all"
              disabled={busy}
              onClick={() => void act(folder => stopPreviewServers(folder))}
              size="xs"
              variant="ghost"
            >
              {copy.stopAll}
            </Button>
          </div>
        ) : null}
      </PopoverContent>
    </Popover>
  )
}

function Empty({ text }: { text: string }) {
  return <p className="px-2 py-2 text-[0.6875rem] text-muted-foreground">{text}</p>
}

function CommandLine({ command, cwd }: { command: string; cwd: string }) {
  return (
    <div className="min-w-0">
      <div className="truncate font-mono text-[0.6875rem]">{command}</div>
      <div className="truncate font-mono text-[0.625rem] text-muted-foreground">{cwd === '.' ? './' : `${cwd}/`}</div>
    </div>
  )
}

function RecipeRow({ busy, onRun, recipe }: { busy: boolean; onRun: () => void; recipe: PreviewRecipeRow }) {
  const { t } = useI18n()

  return (
    <div className="flex items-center gap-2 rounded-md px-2 py-1.5 hover:bg-muted/50" data-slot="preview-servers-recipe">
      <Codicon className="shrink-0 text-muted-foreground" name="play" size="0.75rem" />
      <div className="min-w-0 flex-1">
        <CommandLine command={recipe.command} cwd={recipe.cwd} />
      </div>
      <Button disabled={busy} onClick={onRun} size="xs" variant="outline">
        {t.preview.web.servers.run}
      </Button>
    </div>
  )
}

function ApprovalCard({
  busy,
  onApprove,
  onCancel,
  recipe
}: {
  busy: boolean
  onApprove: () => void
  onCancel: () => void
  recipe: PreviewRecipeRow
}) {
  const { t } = useI18n()
  const copy = t.preview.web.servers

  return (
    <div className="m-1 rounded-md border border-border p-2" data-slot="preview-servers-approval">
      <div className="text-xs font-semibold">{copy.approveTitle}</div>
      <pre className="mt-1.5 overflow-x-auto rounded bg-muted px-2 py-1 font-mono text-[0.6875rem]">{recipe.command}</pre>
      <p className="mt-1.5 text-[0.6875rem] leading-snug text-muted-foreground">
        {copy.approveBody(recipe.cwd === '.' ? './' : `${recipe.cwd}/`, recipe.source)}
      </p>
      <div className="mt-2 flex justify-end gap-1">
        <Button disabled={busy} onClick={onCancel} size="xs" variant="ghost">
          {t.common.cancel}
        </Button>
        <Button data-slot="preview-servers-approve" disabled={busy} onClick={onApprove} size="xs">
          {copy.approveRun}
        </Button>
      </div>
    </div>
  )
}

const STATE_DOT: Record<PreviewServerRow['state'], string> = {
  failed: 'bg-destructive',
  ready: 'bg-ds-success',
  starting: 'bg-ds-warning animate-pulse'
}

function ServerRow({
  busy,
  onOpen,
  onRestart,
  onStop,
  server
}: {
  busy: boolean
  onOpen: () => void
  onRestart: () => void
  onStop: () => void
  server: PreviewServerRow
}) {
  const { t } = useI18n()
  const copy = t.preview.web.servers

  return (
    <div className="rounded-md px-2 py-1.5" data-server-state={server.state} data-slot="preview-servers-server">
      <div className="flex items-center gap-2">
        <span aria-hidden className={cn('size-2 shrink-0 rounded-full', STATE_DOT[server.state])} />
        <div className="min-w-0 flex-1">
          <CommandLine command={server.command} cwd={server.cwd} />
        </div>
        <span className="shrink-0 text-[0.625rem] text-muted-foreground">{copy.states[server.state]}</span>
      </div>
      <div className="mt-1 flex items-center gap-1 pl-4">
        {/* Only a Ready server's address is ours to open; until then it is just where it will be. */}
        {server.state === 'ready' ? (
          <button
            className="truncate font-mono text-[0.6875rem] text-primary underline-offset-2 hover:underline"
            data-slot="preview-servers-url"
            onClick={onOpen}
            type="button"
          >
            {server.url}
          </button>
        ) : (
          <span className="truncate font-mono text-[0.6875rem] text-muted-foreground" data-slot="preview-servers-address">
            {server.url}
          </span>
        )}
        <span className="flex-1" />
        <Button disabled={busy} onClick={onRestart} size="xs" variant="ghost">
          {copy.restart}
        </Button>
        <Button disabled={busy} onClick={onStop} size="xs" variant="ghost">
          {copy.stop}
        </Button>
      </div>
      {server.state === 'failed' ? (
        <div className="mt-1 pl-4">
          <div className="text-[0.6875rem] text-destructive" data-slot="preview-servers-error">
            {server.error}
          </div>
          {server.log_tail ? (
            <pre
              className="mt-1 max-h-40 overflow-auto rounded bg-muted px-2 py-1 font-mono text-[0.625rem] whitespace-pre-wrap"
              data-slot="preview-servers-log"
            >
              {/* The end of the log is what explains the failure. */}
              {server.log_tail
                .split('\n')
                .filter(line => line.trim())
                .slice(-LOG_LINES)
                .join('\n')}
            </pre>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
