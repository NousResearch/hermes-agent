import { type ReactNode, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { parseMcpImport } from '@/lib/mcp-import'

import type {
  LocalMcpDiscoveryResult,
  LocalMcpDiscoveryTarget,
  LocalMcpSource
} from '../../../../electron/mcp-source-types'

import {
  type AddServerAuth,
  type AddServerDraft,
  type AddServerTransport,
  draftFromEntry,
  type DraftPair,
  type DraftValue,
  emptyPair,
  emptyValue,
  EMPTY_ADD_DRAFT
} from './add-server-draft'

type AddCopy = Translations['connectorsPage']['add']

type SetDraft = (patch: Partial<AddServerDraft>) => void

export interface AddServerFormProps {
  discoveryTarget?: LocalMcpDiscoveryTarget
  draft: AddServerDraft
  nameTaken: boolean
  onChange: (next: AddServerDraft) => void
  onDiscoveryFill?: (next: AddServerDraft, target: LocalMcpDiscoveryTarget) => void
}

export function AddServerForm({ discoveryTarget, draft, nameTaken, onChange, onDiscoveryFill }: AddServerFormProps) {
  const { t } = useI18n()
  const copy = t.connectorsPage.add
  const set: SetDraft = patch => onChange({ ...draft, ...patch })

  return (
    <div className="grid gap-4" data-slot="add-server-form">
      {discoveryTarget && onDiscoveryFill && window.hermesDesktop?.discoverLocalMcp && (
        <LocalMcpDiscovery
          copy={copy}
          key={discoveryTarget.profile}
          onFill={next => onDiscoveryFill(next, discoveryTarget)}
          target={discoveryTarget}
        />
      )}
      {draft.importedPolicy && Object.keys(draft.importedPolicy).length > 0 && (
        <Fieldset label={copy.findLocalMcpPolicy}>
          <pre className="whitespace-pre-wrap break-all text-xs">{JSON.stringify(draft.importedPolicy, null, 2)}</pre>
        </Fieldset>
      )}
      <PasteBox copy={copy} onFill={next => onChange({ ...next, importedPolicy: draft.importedPolicy })} previous={draft} />

      <Field label={copy.name}>
        <Input onChange={event => set({ name: event.currentTarget.value })} size="sm" value={draft.name} />
        {nameTaken ? <p className="text-[0.65rem] text-(--ui-red)">{copy.nameTaken}</p> : null}
      </Field>

      <Fieldset label={copy.type}>
        <SegmentedControl
          onChange={(next: AddServerTransport) => set({ transport: next, network: next === 'stdio' ? undefined : draft.network })}
          options={[
            { id: 'stdio', label: copy.typeStdio },
            { id: 'http', label: copy.typeHttp },
            { id: 'sse', label: 'SSE' }
          ]}
          value={draft.transport}
        />
      </Fieldset>

      {draft.transport === 'stdio' ? (
        <StdioFields copy={copy} draft={draft} set={set} />
      ) : (
        <HttpFields copy={copy} draft={draft} set={set} />
      )}
    </div>
  )
}

function StdioFields({ copy, draft, set }: { copy: AddCopy; draft: AddServerDraft; set: SetDraft }) {
  return (
    <>
      <Field label={copy.command}>
        <Input onChange={event => set({ command: event.currentTarget.value })} size="sm" value={draft.command} />
      </Field>

      <ValueRows
        addLabel={copy.addArg}
        label={copy.args}
        onChange={args => set({ args })}
        removeLabel={copy.removeRow}
        rows={draft.args}
      />

      <PairRows
        addLabel={copy.addEnvVar}
        copy={copy}
        label={copy.envVars}
        onChange={env => set({ env })}
        rows={draft.env}
      />

      <ValueRows
        addLabel={copy.addPassthrough}
        label={copy.passthrough}
        onChange={passthrough => set({ passthrough })}
        placeholder={copy.keyPlaceholder}
        removeLabel={copy.removeRow}
        rows={draft.passthrough}
      />

      <Field label={copy.cwd}>
        <Input onChange={event => set({ cwd: event.currentTarget.value })} size="sm" value={draft.cwd} />
      </Field>
    </>
  )
}

const AUTH_OPTIONS: readonly AddServerAuth[] = ['none', 'oauth', 'bearer']

function HttpFields({ copy, draft, set }: { copy: AddCopy; draft: AddServerDraft; set: SetDraft }) {
  const authLabel = { bearer: copy.authBearer, none: copy.authNone, oauth: copy.authOauth }

  return (
    <>
      <Field label={copy.url}>
        <Input onChange={event => set({ url: event.currentTarget.value })} size="sm" value={draft.url} />
      </Field>

      <Fieldset label="Network">
        <SegmentedControl
          onChange={(network: 'auto' | 'local' | 'windows') => set({ network })}
          options={[
            { id: 'local', label: 'Backend' },
            { id: 'windows', label: 'Windows' },
            { id: 'auto', label: 'Auto' }
          ]}
          value={draft.network === 'windows' || draft.network === 'auto' ? draft.network : 'local'}
        />
      </Fieldset>

      <PairRows
        addLabel={copy.addHeader}
        copy={copy}
        label={copy.headers}
        onChange={headers => set({ headers })}
        rows={draft.headers}
      />

      <Fieldset label={copy.auth}>
        <SegmentedControl
          onChange={(next: AddServerAuth) => set({ auth: next })}
          options={AUTH_OPTIONS.map(id => ({ id, label: authLabel[id] }))}
          value={draft.auth}
        />
      </Fieldset>

      {draft.auth === 'bearer' ? (
        <Field label={copy.authBearer}>
          <Input
            onChange={event => set({ bearer: event.currentTarget.value })}
            size="sm"
            type="password"
            value={draft.bearer}
          />
        </Field>
      ) : null}
    </>
  )
}

function PasteBox({
  copy,
  onFill,
  previous
}: {
  copy: AddCopy
  onFill: (next: AddServerDraft) => void
  previous: AddServerDraft
}) {
  const [text, setText] = useState('')
  const [failed, setFailed] = useState(false)

  const read = (value: string) => {
    setText(value)

    if (value.trim() === '') {
      setFailed(false)

      return
    }

    const entries = parseMcpImport(value)

    setFailed(entries === null)

    if (entries !== null) {
      onFill(draftFromEntry(entries[0].name, entries[0].config, previous))
    }
  }

  return (
    <Fieldset label={copy.pasteLabel}>
      <Textarea
        aria-label={copy.pasteLabel}
        className="max-h-32 min-h-16 font-mono text-[0.68rem]"
        onChange={event => read(event.currentTarget.value)}
        placeholder={copy.pastePlaceholder}
        value={text}
      />
      {failed ? <p className="text-[0.65rem] text-(--ui-text-tertiary)">{copy.pasteNoMatch}</p> : null}
    </Fieldset>
  )
}

/** Intentional, per-source discovery; main asks for native consent before any reads. */
function LocalMcpDiscovery({
  copy,
  onFill,
  target
}: {
  copy: AddCopy
  onFill: (next: AddServerDraft) => void
  target: LocalMcpDiscoveryTarget
}) {
  const [source, setSource] = useState<LocalMcpSource>('cursor')
  const [result, setResult] = useState<LocalMcpDiscoveryResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [selected, setSelected] = useState('')
  const serial = useRef(0)
  useEffect(
    () => () => {
      serial.current += 1
    },
    [target.connectionId, target.profile]
  )

  async function discover() {
    const ticket = ++serial.current
    setBusy(true)
    setResult(null)
    setSelected('')
    try {
      const next = await window.hermesDesktop.discoverLocalMcp!({ source, target })
      if (ticket === serial.current)
        setResult(next.status === 'ok' && next.source !== source ? { status: 'refused' } : next)
    } catch {
      if (ticket === serial.current) setResult({ status: 'unavailable' })
    } finally {
      if (ticket === serial.current) setBusy(false)
    }
  }

  return (
    <Fieldset label={copy.findLocalMcp}>
      <p className="text-[0.65rem] text-(--ui-text-tertiary)">{copy.findLocalMcpHint}</p>
      <div className="flex items-center gap-2">
        <select
          aria-label={copy.findLocalMcpSource}
          className="min-w-0 flex-1 rounded border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) px-2 py-1 text-xs"
          disabled={busy}
          onChange={event => {
            const next = event.currentTarget.value
            if (next === 'cursor' || next === 'claude-desktop' || next === 'claude-code-export' || next === 'codex-export' || next === 'hermes-profile-export' || next === 'advertised-manifest' || next === 'running') {
              setSource(next)
              setResult(null)
              setSelected('')
            }
          }}
          value={source}
        >
          <option value="running">Running MCP processes (paths unverified)</option>
          <option value="cursor">Cursor</option>
          <option value="claude-desktop">Claude Desktop</option>
          <option value="claude-code-export">Claude Code (selected JSON)</option>
          <option value="codex-export">Codex (selected TOML/JSON)</option>
          <option value="hermes-profile-export">Hermes profile (selected YAML/JSON)</option>
          <option value="advertised-manifest">Advertised local endpoints (unverified JSON)</option>
        </select>
        <Button disabled={busy} loading={busy} onClick={() => void discover()} size="xs" variant="outline">
          {copy.findLocalMcp}
        </Button>
      </div>
      {result?.status === 'ok' && (
        <>
          {result.candidates.length === 0 && (
            <p className="text-[0.65rem] text-(--ui-text-tertiary)">{copy.findLocalMcpEmpty}</p>
          )}
          {result.skipped > 0 && <p className="text-[0.65rem] text-(--ui-text-tertiary)">{copy.findLocalMcpSkipped}</p>}
          {result.candidates.length > 0 && (
            <label className="grid gap-1">
              <span className="text-xs">{copy.findLocalMcpReview}</span>
              <select
                className="rounded border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) px-2 py-1 text-xs"
                onChange={event => {
                  const value = event.currentTarget.value
                  setSelected(value)
                  const candidate = result.candidates.find(entry => entry.name === value)
                  if (candidate) {
                    const { tools, timeout, connect_timeout } = candidate.config
                    const importedPolicy = {
                      ...(tools === undefined ? {} : { tools }),
                      ...(timeout === undefined ? {} : { timeout }),
                      ...(connect_timeout === undefined ? {} : { connect_timeout })
                    }
                    onFill({ ...draftFromEntry(candidate.name, candidate.config, EMPTY_ADD_DRAFT), importedPolicy })
                  }
                }}
                value={selected}
              >
                <option value="">{copy.findLocalMcpReview}</option>
                {result.candidates.map(candidate => (
                  <option key={candidate.name} value={candidate.name}>
                    {candidate.name}
                  </option>
                ))}
              </select>
            </label>
          )}
        </>
      )}
      {result && result.status !== 'ok' && result.status !== 'cancelled' && (
        <p className="text-[0.65rem] text-(--ui-text-tertiary)">{copy.findLocalMcpUnavailable}</p>
      )}
    </Fieldset>
  )
}

function FieldLabel({ children }: { children: string }) {
  return <span className="text-xs font-medium text-(--ui-text-primary)">{children}</span>
}

function Field({ children, label }: { children: ReactNode; label: string }) {
  return (
    <label className="grid gap-1.5">
      <FieldLabel>{label}</FieldLabel>
      {children}
    </label>
  )
}

function Fieldset({ children, label }: { children: ReactNode; label: string }) {
  return (
    <div aria-label={label} className="grid gap-1.5" role="group">
      <FieldLabel>{label}</FieldLabel>
      {children}
    </div>
  )
}

function TrashButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <Button
      aria-label={label}
      className="shrink-0 text-(--ui-text-tertiary)"
      onClick={onClick}
      size="icon-xs"
      variant="ghost"
    >
      <Codicon name="trash" size="0.8125rem" />
    </Button>
  )
}

function RowsFrame({
  addLabel,
  children,
  label,
  onAdd
}: {
  addLabel: string
  children: ReactNode
  label: string
  onAdd: () => void
}) {
  return (
    <Fieldset label={label}>
      {children}
      <Button className="justify-self-start" onClick={onAdd} size="xs" variant="text">
        {addLabel}
      </Button>
    </Fieldset>
  )
}

function ValueRows({
  addLabel,
  label,
  onChange,
  placeholder,
  removeLabel,
  rows
}: {
  addLabel: string
  label: string
  onChange: (rows: DraftValue[]) => void
  placeholder?: string
  removeLabel: string
  rows: DraftValue[]
}) {
  const replace = (row: DraftValue, value: string) =>
    onChange(rows.map(candidate => (candidate.id === row.id ? { ...row, value } : candidate)))

  return (
    <RowsFrame addLabel={addLabel} label={label} onAdd={() => onChange([...rows, emptyValue()])}>
      {rows.map(row => (
        <div className="flex items-center gap-1.5" key={row.id}>
          <Input
            aria-label={label}
            className="min-w-0 flex-1"
            onChange={event => replace(row, event.currentTarget.value)}
            placeholder={placeholder}
            size="sm"
            value={row.value}
          />
          <TrashButton label={removeLabel} onClick={() => onChange(rows.filter(other => other.id !== row.id))} />
        </div>
      ))}
    </RowsFrame>
  )
}

function PairRows({
  addLabel,
  copy,
  label,
  onChange,
  rows
}: {
  addLabel: string
  copy: AddCopy
  label: string
  onChange: (rows: DraftPair[]) => void
  rows: DraftPair[]
}) {
  const patch = (row: DraftPair, next: Partial<DraftPair>) =>
    onChange(rows.map(candidate => (candidate.id === row.id ? { ...row, ...next } : candidate)))

  return (
    <RowsFrame addLabel={addLabel} label={label} onAdd={() => onChange([...rows, emptyPair()])}>
      {rows.map(row => (
        <div className="flex items-center gap-1.5" key={row.id}>
          <Input
            aria-label={copy.keyPlaceholder}
            className="min-w-0 flex-1"
            onChange={event => patch(row, { key: event.currentTarget.value })}
            placeholder={copy.keyPlaceholder}
            size="sm"
            value={row.key}
          />
          <Input
            aria-label={copy.valuePlaceholder}
            className="min-w-0 flex-1"
            onChange={event => patch(row, { value: event.currentTarget.value })}
            placeholder={copy.valuePlaceholder}
            size="sm"
            value={row.value}
          />
          <TrashButton label={copy.removeRow} onClick={() => onChange(rows.filter(other => other.id !== row.id))} />
        </div>
      ))}
    </RowsFrame>
  )
}
