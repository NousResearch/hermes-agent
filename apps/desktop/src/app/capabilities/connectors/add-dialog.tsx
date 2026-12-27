import { useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { type ProfileScope, testMcpDraft } from '@/hermes'
import { useI18n } from '@/i18n'
import { notifyError } from '@/store/notifications'

import { McpJsonEditor } from '../mcp/mcp-editor'
import type { McpServersController } from '../mcp/use-mcp-servers'

import { type AddServerDraft, EMPTY_ADD_DRAFT, entryOfDraft, isDraftComplete } from './add-server-draft'
import { AddServerForm } from './add-server-form'
import { setMcpBearerToken } from './data/rpc'

export interface AddServerDialogProps {
  controller: McpServersController
  onOpenChange: (open: boolean) => void
  open: boolean
  profile: ProfileScope
}

export function AddServerDialog({ controller, onOpenChange, open, profile }: AddServerDialogProps) {
  const { t } = useI18n()
  const copy = t.connectorsPage.add
  const [draft, setDraft] = useState<AddServerDraft>(EMPTY_ADD_DRAFT)
  const [raw, setRaw] = useState(false)
  const [saving, setSaving] = useState(false)

  const probeEpoch = useRef(0)
  const [testing, setTesting] = useState(false)
  const [status, setStatus] = useState('')
  const mcp = t.settings.mcp
  const oauth = draft.transport === 'http' && draft.auth === 'oauth'
  const bearer = draft.transport === 'http' && draft.auth === 'bearer'
  const name = draft.name.trim()
  const nameTaken = name !== '' && name in controller.servers

  const blocked = saving || testing || nameTaken || !isDraftComplete(draft) || controller.profilePending

  const resetTest = () => {
    probeEpoch.current += 1
    setTesting(false)
    setStatus('')
  }

  const test = async () => {
    const epoch = ++probeEpoch.current
    setTesting(true)
    setStatus(mcp.statusConnecting)
    const body = {
      name,
      ...entryOfDraft(draft),
      ...(bearer ? { auth: 'header', bearer_token: draft.bearer.trim() } : {})
    }

    try {
      const result = await testMcpDraft(body, profile)

      if (epoch === probeEpoch.current) {
        setStatus(
          result.ok
            ? `${t.settings.connections.testOk} · ${t.assistant.mcpSetup.toolCount(result.tool_count)}`
            : result.reason === 'auth_required'
              ? mcp.statusNeedsAuth
              : t.settings.connections.testFailed
        )
      }
    } catch {
      if (epoch === probeEpoch.current) {
        setStatus(t.settings.connections.testFailed)
      }
    } finally {
      if (epoch === probeEpoch.current) {
        setTesting(false)
      }
    }
  }

  const discardRawDraft = () => {
    if (controller.dirty) {
      controller.resetDraft(controller.servers)
    }
  }

  const close = () => {
    resetTest()
    discardRawDraft()
    setDraft(EMPTY_ADD_DRAFT)
    setRaw(false)
    onOpenChange(false)
  }

  const openRaw = () => {
    resetTest()
    controller.addServer()
    setRaw(true)
  }

  const leaveRaw = () => {
    discardRawDraft()
    setRaw(false)
  }

  const save = async () => {
    setSaving(true)

    try {
      if (!(await controller.addServerEntry(name, entryOfDraft(draft)))) {
        return
      }

      if (draft.transport === 'http' && draft.auth === 'bearer' && draft.bearer.trim() !== '') {
        await setMcpBearerToken(profile, name, draft.bearer.trim())
        controller.refetchConfig()
      }

      close()
    } catch (err) {
      notifyError(err, copy.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog onOpenChange={next => (next ? onOpenChange(true) : close())} open={open}>
      <DialogContent
        bodyClassName="gap-0 overflow-hidden p-0"
        className={
          raw ? 'h-[min(40rem,80vh)] min-w-[min(48rem,90vw)]' : 'max-h-[min(44rem,85vh)] min-w-[min(34rem,90vw)]'
        }
        fitContent
      >
        <header className="flex shrink-0 items-center border-b border-(--ui-stroke-tertiary) px-5 py-3">
          <DialogTitle className="text-base font-semibold">{copy.title}</DialogTitle>
        </header>
        <DialogDescription className="sr-only">{copy.hint}</DialogDescription>

        {raw ? (
          <div className="flex min-h-0 flex-1 flex-col">
            <McpJsonEditor controller={controller} />
          </div>
        ) : (
          <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
            <AddServerForm
              draft={draft}
              nameTaken={nameTaken}
              onChange={next => {
                resetTest()
                setDraft(next)
              }}
            />
          </div>
        )}

        {!raw && (
          <div className="shrink-0 px-5 pb-3 text-xs text-muted-foreground" role="status">
            {oauth ? `${mcp.statusNeedsAuth} · ${t.common.save} → ${mcp.authenticate}` : status}
            {draft.transport === 'stdio' && draft.command.trim() && (
              <>
                <p>{mcp.deepLinkStdioWarning}</p>
                <p className="truncate">{t.assistant.mcpSetup.launchCommand(draft.command.trim())}</p>
              </>
            )}
          </div>
        )}
        <footer className="flex shrink-0 items-center gap-2 border-t border-(--ui-stroke-tertiary) px-5 py-3">
          {raw ? (
            <Button onClick={leaveRaw} size="sm" variant="outline">
              {t.common.back}
            </Button>
          ) : (
            <>
              <Button onClick={openRaw} size="sm" variant="outline">
                {copy.editJson}
              </Button>
              <Button
                className="ml-auto"
                disabled={blocked || oauth || (bearer && !draft.bearer.trim())}
                loading={testing}
                onClick={() => void test()}
                size="sm"
                variant="outline"
              >
                {mcp.test}
              </Button>
              <Button disabled={blocked} loading={saving} onClick={() => void save()} size="sm">
                {saving ? t.common.saving : t.common.save}
              </Button>
            </>
          )}
        </footer>
      </DialogContent>
    </Dialog>
  )
}
