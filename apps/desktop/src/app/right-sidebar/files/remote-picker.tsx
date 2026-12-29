import { useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { createRemoteDir, type DesktopFsSessionScope, readDesktopDir, setDesktopFsRemotePicker } from '@/lib/desktop-fs'
import { displayPath, pathLeaf } from '@/lib/display-path'
import { isSubmitEnter } from '@/lib/ime'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
import { cn } from '@/lib/utils'

interface PathStep {
  label: string
  path: string
}

/** The folders of a Windows path, from its drive or network share down. */
function windowsSteps(path: string): PathStep[] {
  const parts = path.split(/[\\/]+/).filter(Boolean)
  // Neither half of `\\server\share` opens alone, so the share is the top folder.
  const share = path.startsWith('\\\\')
  const top = share ? `\\\\${parts.splice(0, 2).join('\\')}` : parts.splice(0, 1)[0]
  const steps = [{ label: top, path: share ? top : `${top}\\` }]
  let folder = top

  for (const label of parts) {
    folder += `\\${label}`
    steps.push({ label, path: folder })
  }

  return steps
}

/** Each folder from the top down to `path`. On a Windows host the top is `/`, the list of its drives. */
function pathSteps(path: string): PathStep[] {
  const steps = [{ label: '/', path: '/' }]

  if (isWindowsAbsolutePath(path)) {
    return [...steps, ...windowsSteps(path)]
  }

  let folder = ''

  for (const label of path.split('/').filter(Boolean)) {
    folder += `/${label}`
    steps.push({ label, path: folder })
  }

  return steps
}

function clean(path: string) {
  return isWindowsAbsolutePath(path) ? windowsSteps(path).at(-1)!.path : path.replace(/\/+$/, '') || '/'
}

function parentDir(path: string) {
  return pathSteps(path).at(-2)?.path ?? '/'
}

function pathName(path: string) {
  return pathLeaf(path) || path
}

// One path segment only: the new folder goes directly under the current one.
function validFolderName(name: string) {
  return Boolean(name) && name !== '.' && name !== '..' && !/[/\\]/.test(name)
}

function childPath(parent: string, name: string) {
  const base = clean(parent)
  const separator = isWindowsAbsolutePath(base) ? '\\' : '/'

  return base.endsWith(separator) ? `${base}${name}` : `${base}${separator}${name}`
}

interface PendingSelection {
  defaultPath: string
  resolve: (paths: string[]) => void
  /** Whose filesystem this pick browses (a machine's agent); absent = the window's. */
  scope?: DesktopFsSessionScope
  title: string
}

export function RemoteFolderPicker() {
  const { t } = useI18n()
  const r = t.rightSidebar
  const [pending, setPending] = useState<PendingSelection | null>(null)
  const [currentPath, setCurrentPath] = useState('/')
  const [entries, setEntries] = useState<Array<{ name: string; path: string }>>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  // null = not naming a new folder; a string is the name being typed.
  const [newFolderName, setNewFolderName] = useState<string | null>(null)
  const [newFolderError, setNewFolderError] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)
  // Bumped whenever a pick ends or is replaced: a New folder reply from an earlier pick is dropped.
  const pickGeneration = useRef(0)
  // The open pick's resolver, so a newer pick can settle (empty) the one it replaces.
  const pendingResolve = useRef<((paths: string[]) => void) | null>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- holds the open pick's resolver; no reactive state is copied.
  useEffect(() => {
    setDesktopFsRemotePicker({
      selectPaths: (options, scope) =>
        new Promise(resolve => {
          const defaultPath = clean(options?.defaultPath || '/')
          // A newer pick replaces the open one: its caller gets an empty answer (never hangs
          // busy) and its in-flight New folder can no longer move or relabel this pick.
          pickGeneration.current += 1
          pendingResolve.current?.([])
          pendingResolve.current = resolve
          setCurrentPath(defaultPath)
          setNewFolderName(null)
          setNewFolderError(null)
          setCreating(false)
          setPending({ defaultPath, resolve, scope, title: options?.title || r.remotePickerTitle })
        })
    })

    return () => setDesktopFsRemotePicker(null)
  }, [r.remotePickerTitle])

  useEffect(() => {
    if (!pending) {
      return
    }

    let active = true
    setLoading(true)
    setError(null)

    void (pending.scope ? readDesktopDir(currentPath, pending.scope) : readDesktopDir(currentPath))
      .then(result => {
        if (!active) {
          return
        }

        if (result.error) {
          setError(result.error)
          setEntries([])

          return
        }

        setEntries(
          result.entries.filter(entry => entry.isDirectory).map(entry => ({ name: entry.name, path: entry.path }))
        )
      })
      .catch(err => {
        if (active) {
          setError(err instanceof Error ? err.message : String(err))
          setEntries([])
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false)
        }
      })

    return () => {
      active = false
    }
  }, [currentPath, pending])

  const crumbs = useMemo(() => pathSteps(currentPath), [currentPath])
  // The list of drives is not a folder: nothing can be picked or created there.
  const onDriveList = currentPath === '/' && entries.some(entry => /^[A-Za-z]:\\?$/.test(entry.path))

  const cancelNewFolder = () => {
    setNewFolderName(null)
    setNewFolderError(null)
  }

  const navigate = (path: string) => {
    cancelNewFolder()
    setCurrentPath(path)
  }

  const close = (paths: string[] = []) => {
    pickGeneration.current += 1

    if (pending && pendingResolve.current === pending.resolve) {
      pendingResolve.current = null
    }

    pending?.resolve(paths)
    setPending(null)
    setEntries([])
    setError(null)
    cancelNewFolder()
  }

  const createFolder = async () => {
    const name = (newFolderName ?? '').trim()

    if (creating) {
      return
    }

    if (!validFolderName(name)) {
      setNewFolderError(r.remotePickerInvalidFolderName)

      return
    }

    setCreating(true)
    setNewFolderError(null)
    const generation = pickGeneration.current
    const current = () => pickGeneration.current === generation
    const target = childPath(currentPath, name)

    try {
      const created = await (pending?.scope ? createRemoteDir(target, pending.scope) : createRemoteDir(target))

      if (current()) {
        navigate(clean(created))
      }
    } catch (err) {
      if (current()) {
        setNewFolderError(r.remotePickerCreateFolderFailed(err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (current()) {
        setCreating(false)
      }
    }
  }

  return (
    <Dialog onOpenChange={open => !open && close()} open={Boolean(pending)}>
      <DialogContent
        bodyClassName="flex min-h-0 flex-col gap-0 overflow-hidden p-0"
        className="h-[min(36rem,calc(100vh-4rem))] max-w-lg"
        onEscapeKeyDown={event => {
          // One cancel gesture does one thing: Escape abandons the name first.
          if (newFolderName !== null) {
            event.preventDefault()
            cancelNewFolder()
          }
        }}
      >
        <div className="shrink-0 border-b border-border/70 px-4 py-3">
          <DialogTitle className="text-sm">{pending?.title || r.remotePickerTitle}</DialogTitle>
          <DialogDescription className="mt-1 text-xs">{r.remotePickerDescription}</DialogDescription>
        </div>

        <div className="flex min-h-0 flex-1 flex-col">
          <div className="shrink-0 flex flex-wrap items-center gap-1 border-b border-border/50 px-3 py-2 text-xs text-muted-foreground">
            {crumbs.map((crumb, index) => (
              <button
                className={cn(
                  'rounded px-1.5 py-0.5 hover:bg-muted hover:text-foreground',
                  index === crumbs.length - 1 && 'text-foreground'
                )}
                key={crumb.path}
                onClick={() => navigate(crumb.path)}
                type="button"
              >
                {crumb.label}
              </button>
            ))}
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-2">
            <FolderRow disabled={currentPath === '/'} name=".." onClick={() => navigate(parentDir(currentPath))} />
            {newFolderName !== null && (
              <div className="px-2 py-1">
                <div className="flex items-center gap-2">
                  <Codicon className="text-(--ui-text-secondary)" name="new-folder" size="0.875rem" />
                  <Input
                    aria-invalid={Boolean(newFolderError)}
                    aria-label={r.remotePickerFolderName}
                    autoFocus
                    disabled={creating}
                    onChange={event => {
                      setNewFolderName(event.target.value)
                      setNewFolderError(null)
                    }}
                    onKeyDown={event => {
                      if (isSubmitEnter(event)) {
                        event.preventDefault()
                        void createFolder()
                      }
                    }}
                    placeholder={r.remotePickerFolderName}
                    size="sm"
                    value={newFolderName}
                  />
                  <Button
                    aria-label={r.remotePickerCreateFolder}
                    disabled={creating}
                    onClick={() => void createFolder()}
                    size="icon-xs"
                    variant="ghost"
                  >
                    <Codicon name={creating ? 'loading' : 'check'} size="0.875rem" spinning={creating} />
                  </Button>
                </div>
                {newFolderError && (
                  <div className="mt-1 pl-6">
                    <FieldHint error>{newFolderError}</FieldHint>
                  </div>
                )}
              </div>
            )}
            {loading ? (
              <div className="flex items-center gap-2 px-2 py-3 text-xs text-muted-foreground">
                <Codicon name="loading" size="0.8rem" spinning />
                {r.loadingFiles}
              </div>
            ) : error ? (
              <div className="px-2 py-3 text-xs text-destructive">{r.unreadableBody(error)}</div>
            ) : entries.length === 0 ? (
              <div className="px-2 py-3 text-xs text-muted-foreground">{r.emptyBody}</div>
            ) : (
              entries.map(entry => (
                <FolderRow key={entry.path} name={pathName(entry.path)} onClick={() => navigate(entry.path)} />
              ))
            )}
          </div>
        </div>

        <div className="shrink-0 flex items-center justify-between gap-2 border-t border-border/70 px-4 py-3">
          <div className="min-w-0 truncate text-xs text-muted-foreground">{displayPath(currentPath)}</div>
          <div className="flex shrink-0 items-center gap-2">
            <Button
              disabled={newFolderName !== null || Boolean(error) || onDriveList}
              onClick={() => setNewFolderName('')}
              size="sm"
              variant="ghost"
            >
              <Codicon name="new-folder" size="0.875rem" />
              {r.remotePickerNewFolder}
            </Button>
            <Button onClick={() => close()} size="sm" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button disabled={onDriveList} onClick={() => close([currentPath])} size="sm">
              {r.remotePickerSelect}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}

function FolderRow({ disabled = false, name, onClick }: { disabled?: boolean; name: string; onClick: () => void }) {
  return (
    <button
      className="row-hover flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-(--ui-text-secondary) hover:text-foreground disabled:pointer-events-none disabled:opacity-40"
      disabled={disabled}
      onClick={onClick}
      type="button"
    >
      <Codicon name="folder" size="0.875rem" />
      <span className="min-w-0 truncate">{name}</span>
    </button>
  )
}
