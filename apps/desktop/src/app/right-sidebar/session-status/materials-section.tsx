import { type ReactElement, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import type { ChatItems } from '@/app/chat/items/use-chat-items'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { writeClipboardText } from '@/lib/clipboard'
import { openExternalLink } from '@/lib/external-link'
import { localPreviewTarget, normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { canonicalizeMediaValue, mediaOrigin } from '@/lib/session-materials'
import type { FileOpKind, SessionMaterialsSummary } from '@/lib/session-materials'
import { openArtifact } from '@/store/artifacts'
import { notify, notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $focusedRuntimeId } from '@/store/session-states'

import { type SessionStatusCopy, useSessionStatusCopy } from './session-status-copy'

type Category = 'files' | 'outputs' | 'shell' | 'skills' | 'tools' | 'web'
type Filter = 'all' | Category

const CATEGORIES: readonly Category[] = ['files', 'outputs', 'web', 'skills', 'shell', 'tools']
/** Primary materials shown in the default "All" overview card; shell & tools live on their own tabs
 *  unless the user actively filters by search query. */
const OVERVIEW_CATEGORIES: readonly Category[] = ['files', 'outputs', 'web', 'skills']
const ALL_PREVIEW_ROWS = 3
const COPIED_MS = 1500

interface OutputRow {
  key: string
  kind: 'artifact' | 'file' | 'image'
  onOpen: () => void
  title: string
  /** Tooltip: the full remote URL, so what opens externally is visible. */
  tooltip?: string
}

interface WebRow {
  key: string
  kind: 'search' | 'url'
  value: string
  label: string
  calls: number
}

const OP_PRIORITY: readonly FileOpKind[] = ['created', 'edited', 'read', 'searched']

const primaryOp = (ops: readonly FileOpKind[]): FileOpKind =>
  OP_PRIORITY.find(candidate => ops.includes(candidate)) ?? ops[0] ?? 'read'

const isHttp = (value: string) => {
  try {
    const protocol = new URL(value).protocol

    return protocol === 'http:' || protocol === 'https:'
  } catch {
    return false
  }
}

const opLabel = (copy: SessionStatusCopy, op: FileOpKind) =>
  ({ created: copy.opCreated, edited: copy.opEdited, read: copy.opRead, searched: copy.opSearched })[op]

/** The chat that owns this pane, captured before any async preview work. */
export interface MaterialsOwner {
  connectionId?: null | string
  focusedId: null | string
  isRemote: boolean
  profile?: null | string
  runtimeId: null | string
}

interface MaterialsSectionProps {
  cwd: string
  items: ChatItems
  materials: SessionMaterialsSummary
  owner: MaterialsOwner
}

/** Calm Portal Materials section: rounded pill filter chips, optional search toggle, and ONE
 *  rounded card of airy 36px single-line rows. */
export function MaterialsSection({ cwd, items, materials, owner }: MaterialsSectionProps): ReactElement {
  const copy = useSessionStatusCopy()
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const [copied, setCopied] = useState<null | string>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  // Lifetime flags live on one object so effect setup/cleanup mutate a field, not a mirrored `.current`.
  const mountedRef = useRef({ alive: true, copyGeneration: 0 })
  const searchInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    const life = mountedRef.current

    life.alive = true

    return () => {
      life.alive = false
      life.copyGeneration += 1

      if (timer.current) {
        clearTimeout(timer.current)
      }
    }
  }, [])

  const { connectionId, focusedId, isRemote, profile, runtimeId } = owner

  /** Open a local filesystem path in the preview rail, for the chat that asked — and only if it
   *  is still the focused one when the async normalization lands. Remote http(s) targets always
   *  route externally; non-file resolved targets are rejected at the boundary. */
  const openLocalPath = useCallback(
    (rawPath: string) => {
      const path = canonicalizeMediaValue(rawPath)
      const origin = mediaOrigin(path)

      if (origin === 'remote') {
        openExternalLink(path)

        return
      }

      if (origin !== 'local') {
        notify({ kind: 'warning', title: copy.cannotPreview, message: rawPath })

        return
      }

      const captured = { connectionId, focusedId, isRemote, profile, runtimeId }

      const resolve = captured.isRemote
        ? // A remote chat's paths are not on this machine: never stat them with the local bridge.
          Promise.resolve(localPreviewTarget(path, cwd || undefined))
        : normalizeOrLocalPreviewTarget(path, cwd || undefined, {
            sessionId: captured.runtimeId ?? captured.focusedId,
            owner: { connectionId: captured.connectionId ?? undefined, profile: captured.profile || undefined }
          })

      void resolve
        .then(target => {
          if (
            !mountedRef.current.alive ||
            $focusedStoredSessionId.get() !== captured.focusedId ||
            $focusedRuntimeId.get() !== captured.runtimeId
          ) {
            return
          }

          if (!target || target.kind !== 'file') {
            notify({ kind: 'warning', title: copy.cannotPreview, message: path })

            return
          }

          openPreview(target, captured.focusedId, captured.runtimeId, captured.profile, captured.connectionId)
        })
        .catch(error => notifyError(error, path))
    },
    [connectionId, copy.cannotPreview, cwd, focusedId, isRemote, profile, runtimeId]
  )

  const outputs = useMemo<OutputRow[]>(() => {
    const seen = new Set<string>()
    const rows: OutputRow[] = []

    const add = (row: OutputRow, dedupe: string) => {
      if (!seen.has(dedupe)) {
        seen.add(dedupe)
        rows.push(row)
      }
    }

    // http(s) media is a remote URL: it opens in the system browser, never in the authenticated preview webview.
    const openValue = (rawValue: string) => () => {
      const value = canonicalizeMediaValue(rawValue)
      const origin = mediaOrigin(value)

      if (origin === 'remote') {
        openExternalLink(value)
      } else if (origin === 'local') {
        openLocalPath(value)
      }
    }

    const tipOf = (rawValue: string) => {
      const value = canonicalizeMediaValue(rawValue)

      return mediaOrigin(value) === 'remote' ? value : undefined
    }

    for (const artifact of items.artifacts) {
      add(
        {
          key: `artifact:${artifact.id}`,
          kind: 'artifact',
          onOpen: () => openArtifact(artifact.id),
          title: artifact.title
        },
        `artifact:${artifact.id}`
      )
    }

    for (const item of items.files) {
      if (mediaOrigin(item.value) === null) {
        continue
      }

      add(
        {
          key: `item:${item.id}`,
          kind: item.kind === 'image' ? 'image' : 'file',
          onOpen: openValue(item.value),
          title: item.label,
          tooltip: tipOf(item.value)
        },
        `value:${item.value}`
      )
    }

    for (const media of materials.media) {
      add(
        {
          key: media.id,
          kind: media.kind,
          onOpen: openValue(media.value),
          title: media.label,
          tooltip: tipOf(media.value)
        },
        `value:${media.value}`
      )
    }

    return rows
  }, [items.artifacts, items.files, materials.media, openLocalPath])

  const web = useMemo<WebRow[]>(() => {
    const seen = new Set<string>()
    const rows: WebRow[] = []

    for (const entry of materials.web) {
      if (entry.kind === 'url' && !isHttp(entry.value)) {
        continue
      }

      seen.add(`${entry.kind}:${entry.value}`)
      rows.push({
        calls: entry.calls,
        key: `${entry.kind}:${entry.value}`,
        kind: entry.kind,
        label: entry.label,
        value: entry.value
      })
    }

    for (const link of items.links) {
      const href = link.href || link.value

      if (!isHttp(href) || seen.has(`url:${href}`) || seen.has(`url:${new URL(href).href}`)) {
        continue
      }

      seen.add(`url:${href}`)
      rows.push({ calls: 1, key: `url:${href}`, kind: 'url', label: link.label || href, value: href })
    }

    return rows
  }, [items.links, materials.web])

  const needle = query.trim().toLowerCase()
  const match = (...parts: string[]) => !needle || parts.some(part => part.toLowerCase().includes(needle))

  const rows = {
    files: materials.files.filter(file => match(file.name, file.path)),
    outputs: outputs.filter(row => match(row.title)),
    shell: materials.shell.filter(row => match(row.command, row.rawCommand)),
    skills: materials.skills.filter(row => match(row.name)),
    tools: materials.tools.filter(row => match(row.name)),
    web: web.filter(row => match(row.label, row.value))
  }

  const totals: Record<Category, number> = {
    files: materials.files.length,
    outputs: outputs.length,
    shell: materials.shell.length,
    skills: materials.skills.length,
    tools: materials.tools.length,
    web: web.length
  }

  const total = CATEGORIES.reduce((sum, key) => sum + totals[key], 0)
  const present = CATEGORIES.filter(key => totals[key] > 0)
  const active: Filter = filter === 'all' || present.includes(filter) ? filter : 'all'

  // In "All" without a search query, show primary conversation materials (files/outputs/web/skills)
  // if any exist — keeping shell & tools cleanly tucked on their own pill tabs to prevent fatigue.
  // If a chat ONLY has shell/tools, show them cleanly so the card is never empty.
  const overviewPresent = OVERVIEW_CATEGORIES.filter(key => rows[key].length > 0)
  const allPool = needle || overviewPresent.length === 0 ? CATEGORIES : OVERVIEW_CATEGORIES
  const shown = active === 'all' ? allPool.filter(key => rows[key].length > 0) : rows[active].length > 0 ? [active] : []

  const labels: Record<Category, string> = {
    files: copy.files,
    outputs: copy.outputs,
    shell: copy.shell,
    skills: copy.skills,
    tools: copy.tools,
    web: copy.web
  }

  const copyCommand = (rawCommand: string) => {
    const generation = ++mountedRef.current.copyGeneration

    void writeClipboardText(rawCommand)
      .then(() => {
        if (!mountedRef.current.alive || generation !== mountedRef.current.copyGeneration) {
          return
        }

        setCopied(rawCommand)

        if (timer.current) {
          clearTimeout(timer.current)
        }

        timer.current = setTimeout(() => setCopied(null), COPIED_MS)
      })
      .catch(error => notifyError(error, copy.copyCommand))
  }

  const toggleSearch = () => {
    setSearchOpen(open => {
      if (open) {
        setQuery('')

        return false
      }

      requestAnimationFrame(() => searchInputRef.current?.focus())

      return true
    })
  }

  const maxCalls = Math.max(1, ...materials.tools.map(tool => tool.calls))

  const section = (key: Category): ReactElement => {
    const list = rows[key]
    const limit = active === 'all' && !needle ? ALL_PREVIEW_ROWS : list.length
    const hidden = list.length - limit

    return (
      <div className="ss-mat-group" data-material={key} key={key}>
        {active === 'all' && (
          <div className="ss-subhead">
            <span>{labels[key]}</span>
            {hidden > 0 && (
              <button className="ss-see-all" onClick={() => setFilter(key)} type="button">
                {copy.seeAll} ({list.length})
              </button>
            )}
          </div>
        )}

        {key === 'files' &&
          rows.files.slice(0, limit).map(file => {
            const op = primaryOp(file.ops)

            return (
              <Tip key={file.path} label={file.path}>
                <button className="ss-mrow" data-row="file" onClick={() => openLocalPath(file.path)} type="button">
                  <Codicon className="ss-mrow-icon" name="file" size="1rem" />
                  <span className="ss-mrow-title ss-truncate">{file.name}</span>
                  <span className="ss-mrow-meta" data-op={op}>
                    {opLabel(copy, op)}
                  </span>
                </button>
              </Tip>
            )
          })}

        {key === 'outputs' &&
          rows.outputs.slice(0, limit).map(row => (
            <Tip key={row.key} label={row.tooltip}>
              <button
                aria-label={row.tooltip && row.tooltip !== row.title ? `${row.title} (${row.tooltip})` : undefined}
                className="ss-mrow"
                data-row="output"
                onClick={row.onOpen}
                type="button"
              >
                <Codicon
                  className="ss-mrow-icon"
                  name={row.kind === 'image' ? 'file-media' : row.kind === 'artifact' ? 'code' : 'file'}
                  size="1rem"
                />
                <span className="ss-mrow-title ss-truncate">{row.title}</span>
                <Codicon className="ss-mrow-icon" name="chevron-right" size="0.8125rem" />
              </button>
            </Tip>
          ))}

        {key === 'web' &&
          rows.web.slice(0, limit).map(row =>
            row.kind === 'url' ? (
              <Tip key={row.key} label={row.value}>
                <button className="ss-mrow" data-row="url" onClick={() => openExternalLink(row.value)} type="button">
                  <Codicon className="ss-mrow-icon" name="globe" size="1rem" />
                  <span className="ss-mrow-title ss-truncate">{row.label}</span>
                  {row.calls > 1 && <span className="ss-mrow-meta ss-num">×{row.calls}</span>}
                </button>
              </Tip>
            ) : (
              <div className="ss-mrow" data-row="search" data-static="" key={row.key}>
                <Codicon className="ss-mrow-icon" name="search" size="1rem" />
                <span className="ss-mrow-title ss-truncate">{row.label}</span>
                {row.calls > 1 && <span className="ss-mrow-meta ss-num">×{row.calls}</span>}
              </div>
            )
          )}

        {key === 'skills' &&
          rows.skills.slice(0, limit).map(skill => (
            <div className="ss-mrow" data-row="skill" data-static="" key={`${skill.action}:${skill.name}`}>
              <Codicon className="ss-mrow-icon" name="book" size="1rem" />
              <span className="ss-mrow-title ss-truncate">{skill.name}</span>
              <span className="ss-mrow-meta" data-op={skill.action === 'managed' ? 'edited' : 'read'}>
                {skill.action === 'managed' ? copy.opEdited : copy.opRead}
              </span>
            </div>
          ))}

        {key === 'shell' &&
          rows.shell.slice(0, limit).map(row => (
            <div className="ss-mrow" data-row="shell" data-static="" key={row.rawCommand}>
              <Codicon className="ss-mrow-icon" name="terminal" size="1rem" />
              <span className="ss-mrow-title ss-mono ss-truncate" title={row.rawCommand}>
                {row.command}
              </span>
              {(row.hasError || row.interrupted) && (
                <Codicon
                  className="ss-flag"
                  data-testid="shell-flag"
                  name={row.interrupted ? 'debug-stop' : 'error'}
                  size="0.8125rem"
                />
              )}
              <Tip label={copied === row.rawCommand ? copy.copied : copy.copyCommand}>
                <button
                  aria-label={copied === row.rawCommand ? copy.copied : copy.copyCommand}
                  className="ss-icon-btn"
                  onClick={() => copyCommand(row.rawCommand)}
                  type="button"
                >
                  {copied === row.rawCommand ? (
                    <Codicon name="check" size="0.8125rem" />
                  ) : (
                    <Codicon name="copy" size="0.8125rem" />
                  )}
                </button>
              </Tip>
            </div>
          ))}

        {key === 'tools' &&
          rows.tools.slice(0, limit).map(tool => (
            <div className="ss-mrow" data-row="tool" data-static="" key={tool.name}>
              <Codicon className="ss-mrow-icon" name="tools" size="1rem" />
              <span className="ss-mrow-title ss-truncate">{tool.name}</span>
              <span aria-hidden className="ss-tool-track">
                <span style={{ width: `${(tool.calls / maxCalls) * 100}%` }} />
              </span>
              {tool.errors > 0 && <span className="ss-flag ss-num">{tool.errors}!</span>}
              <span className="ss-mrow-meta ss-num">{tool.calls}</span>
            </div>
          ))}
      </div>
    )
  }

  return (
    <section aria-label={copy.materials} className="ss-section" data-section="materials">
      <div className="ss-section-head">
        <span className="ss-section-lead">
          <span>{copy.materials}</span>
          {total > 0 && <span className="ss-count-pill ss-num">{total}</span>}
        </span>

        {total > 0 && (
          <Tip label={copy.searchPlaceholder}>
            <button
              aria-label={copy.searchPlaceholder}
              aria-pressed={searchOpen}
              className="ss-icon-btn"
              data-testid="materials-search-toggle"
              onClick={toggleSearch}
              type="button"
            >
              <Codicon name="search" size="0.875rem" />
            </button>
          </Tip>
        )}
      </div>

      {total === 0 ? (
        <div className="ss-card">
          <p className="ss-muted" data-testid="materials-empty">
            {copy.emptyFresh}
          </p>
        </div>
      ) : (
        <>
          <div aria-label={copy.materials} className="ss-chips" role="group">
            {(['all', ...present] as const).map(key => (
              <button
                aria-pressed={active === key}
                className="ss-chip"
                data-chip={key}
                key={key}
                onClick={() => setFilter(key)}
                type="button"
              >
                {key === 'all' ? copy.all : labels[key]}
                {key !== 'all' && <span className="ss-chip-count ss-num">{totals[key]}</span>}
              </button>
            ))}
          </div>

          {(searchOpen || query.length > 0) && (
            <input
              aria-label={copy.searchPlaceholder}
              className="ss-search"
              onChange={event => setQuery(event.target.value)}
              placeholder={copy.searchPlaceholder}
              ref={searchInputRef}
              type="search"
              value={query}
            />
          )}

          <div className="ss-card">
            {shown.length === 0 ? (
              <p className="ss-muted" data-testid="materials-filtered-empty">
                {copy.emptyFiltered}
              </p>
            ) : (
              shown.map(section)
            )}
          </div>
        </>
      )}
    </section>
  )
}
