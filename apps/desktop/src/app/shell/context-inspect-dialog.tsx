import { compactNumber, type ContextPreludeTool, type SessionContextInspectResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { CopyButton } from '@/components/ui/copy-button'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { SearchField } from '@/components/ui/search-field'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'

type GatewayRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

interface ContextInspectDialogProps {
  onOpenChange: (open: boolean) => void
  open: boolean
  requestGateway: GatewayRequester
  sessionId: null | string
}

/** The session the inspector shows, with the session-routed requester that reaches its owner. The
 *  statusbar popover opens it, then closes itself, so the dialog lives outside the menu. */
const $contextInspectTarget = atom<null | { requestGateway: GatewayRequester; sessionId: string }>(null)

/** The popover's "view system prompt and tools" action for *sessionId*, or undefined with none focused. */
export function useOpenContextInspect(sessionId: null | string, requestGateway: GatewayRequester) {
  const open = useCallback(
    () => sessionId && $contextInspectTarget.set({ requestGateway, sessionId }),
    [requestGateway, sessionId]
  )

  return sessionId ? open : undefined
}

/** Mounted once beside the statusbar: renders the inspector for whichever session opened it. */
export function ContextInspectHost() {
  const target = useStore($contextInspectTarget)

  return (
    <ContextInspectDialog
      onOpenChange={open => !open && $contextInspectTarget.set(null)}
      open={target !== null}
      requestGateway={target?.requestGateway ?? rejectRequest}
      sessionId={target?.sessionId ?? null}
    />
  )
}

const rejectRequest: GatewayRequester = () => Promise.reject(new Error('no session'))

export interface PromptSection {
  body: string
  title: null | string
}

/** Split a system prompt at its top-level `# ` headings, so each part folds on its own. Text ahead
 *  of the first heading is an untitled opening section. A `# comment` inside a fenced code block (project
 *  instructions are full of them) is not a heading. */
export function splitPromptSections(text: string): PromptSection[] {
  const sections: PromptSection[] = []
  let current: PromptSection = { body: '', title: null }
  let fence = ''

  for (const line of text.split('\n')) {
    const [, marks = '', rest = ''] = /^ {0,3}(`{3,}(?=[^`]*$)|~{3,})(.*)$/.exec(line) ?? []

    if (!fence) {
      fence = marks
    } else if (marks.startsWith(fence) && !rest.trim()) {
      fence = ''
    }

    const heading = fence ? null : /^# (.+)$/.exec(line)

    if (heading) {
      if (current.body.trim() || current.title !== null) {
        sections.push(current)
      }

      current = { body: '', title: heading[1].trim() }

      continue
    }

    current.body += current.body || current.title !== null ? `\n${line}` : line
  }

  if (current.body.trim() || current.title !== null) {
    sections.push(current)
  }

  return sections
}

/** The context inspector: the system prompt and tool definitions the session's model receives,
 *  read from the gateway (`session.context_inspect`) each time it opens. Read-only. */
export function ContextInspectDialog({ onOpenChange, open, requestGateway, sessionId }: ContextInspectDialogProps) {
  const { t } = useI18n()
  const copy = t.shell.statusbar.contextUsagePanel.inspect
  const [result, setResult] = useState<null | SessionContextInspectResult>(null)
  const [failed, setFailed] = useState(false)
  const [filter, setFilter] = useState('')

  useEffect(() => {
    if (!open || !sessionId) {
      return
    }

    let cancelled = false
    setResult(null)
    setFailed(false)
    void requestGateway<SessionContextInspectResult>('session.context_inspect', { session_id: sessionId })
      .then(next => !cancelled && setResult(next))
      .catch(() => !cancelled && setFailed(true))

    return () => {
      cancelled = true
    }
  }, [open, requestGateway, sessionId])

  const sections = useMemo(() => splitPromptSections(result?.system_prompt ?? ''), [result?.system_prompt])
  const needle = filter.trim().toLowerCase()

  const tools = useMemo(
    () =>
      (result?.tools ?? []).filter(
        tool => !needle || tool.name.toLowerCase().includes(needle) || tool.description.toLowerCase().includes(needle)
      ),
    [needle, result?.tools]
  )

  const sourceNote = result
    ? ({ live: copy.sourceLive, none: copy.sourceNone, stored: copy.sourceStored }[result.source] ?? '')
    : ''

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent
        bodyClassName="gap-0 overflow-hidden p-0"
        className="h-[min(44rem,85vh)] min-w-[min(48rem,92vw)]"
        data-testid="context-inspect-dialog"
        fitContent
      >
        <header className="flex shrink-0 flex-col gap-0.5 border-b border-(--ui-stroke-tertiary) px-5 py-3">
          <DialogTitle className="text-base font-semibold">{copy.title}</DialogTitle>
          <DialogDescription className="text-[0.72rem] text-(--ui-text-secondary)">
            {copy.description} {sourceNote}
          </DialogDescription>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4 text-[0.75rem]">
          {failed && <p className="text-(--ui-text-secondary)">{copy.failed}</p>}
          {!failed && !result && (
            <p className="inline-flex items-center gap-1.5 text-(--ui-text-secondary)">
              <Loader2 className="size-3 animate-spin" />
              {t.common.loading}
            </p>
          )}
          {result && (
            <div className="flex flex-col gap-5">
              <section className="flex flex-col gap-1.5" data-slot="context-inspect-prompt">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-medium text-foreground">
                    {copy.systemPrompt}{' '}
                    <span className="font-normal text-(--ui-text-secondary)">
                      {copy.tokens(compactNumber(result.system_prompt_tokens))}
                    </span>
                  </h3>
                  {result.system_prompt && <CopyButton buttonSize="xs" text={result.system_prompt} />}
                </div>
                {sections.map((section, index) => (
                  <FoldRow key={index} label={section.title ?? copy.preamble}>
                    <pre className="whitespace-pre-wrap break-words font-mono text-[0.6875rem] leading-relaxed">
                      {section.body.trim()}
                    </pre>
                  </FoldRow>
                ))}
              </section>

              <section className="flex flex-col gap-1.5" data-slot="context-inspect-tools">
                <div className="flex items-center justify-between gap-3">
                  <h3 className="shrink-0 font-medium text-foreground">{copy.tools(result.tools.length)}</h3>
                  <SearchField
                    aria-label={copy.filterTools}
                    containerClassName="w-56"
                    onChange={setFilter}
                    placeholder={copy.filterTools}
                    value={filter}
                  />
                </div>
                {tools.map(tool => (
                  <ToolRow key={tool.name} tool={tool} />
                ))}
                {!tools.length && <p className="text-(--ui-text-secondary)">{copy.noTools}</p>}
              </section>
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  )
}

function ToolRow({ tool }: { tool: ContextPreludeTool }) {
  const { t } = useI18n()
  const copy = t.shell.statusbar.contextUsagePanel.inspect
  const schema = JSON.stringify(tool.parameters ?? {}, null, 2)

  return (
    <FoldRow detail={copy.tokens(compactNumber(tool.tokens))} label={tool.name} mono>
      {tool.description && <p className="whitespace-pre-wrap text-(--ui-text-secondary)">{tool.description}</p>}
      <pre className="overflow-x-auto rounded-md bg-(--ui-bg-elevated) p-2 font-mono text-[0.6875rem]">{schema}</pre>
    </FoldRow>
  )
}

function FoldRow({
  children,
  detail,
  label,
  mono = false
}: {
  children: React.ReactNode
  detail?: string
  label: string
  mono?: boolean
}) {
  const [open, setOpen] = useState(false)

  return (
    <div className="rounded-md border border-(--ui-stroke-tertiary)">
      <button
        aria-expanded={open}
        className="flex w-full items-center gap-1.5 px-2 py-1.5 text-left hover:bg-(--ui-bg-elevated)"
        onClick={() => setOpen(value => !value)}
        type="button"
      >
        <DisclosureCaret open={open} />
        <span className={mono ? 'truncate font-mono' : 'truncate'}>{label}</span>
        {detail && <span className="ml-auto shrink-0 tabular-nums text-(--ui-text-secondary)">{detail}</span>}
      </button>
      {open && <div className="flex flex-col gap-1.5 border-t border-(--ui-stroke-tertiary) px-2 py-2">{children}</div>}
    </div>
  )
}
