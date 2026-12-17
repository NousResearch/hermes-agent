import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useState } from 'react'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { ExternalLink } from '@/lib/external-link'

import type { CatalogComponentFile, CatalogEntry } from './catalog-data'

/** A preview shows the start of the file; instructions longer than this are read in the repository. */
const PREVIEW_CHARS = 20_000

/** The key a user's review of a moved pin is recorded under, or null when the inventory needs no review
 *  (none listed, or listed for the commit the entry installs). */
export function componentReviewKey(entry: CatalogEntry): null | string {
  const components = entry.components

  return components && !components.current ? `${entry.id}@${entry.sha}` : null
}

/** Moved pins the user confirmed reviewing this run, by `componentReviewKey`. */
const $reviewedPins = atom<ReadonlySet<string>>(new Set())

function setPinReviewed(key: string, reviewed: boolean) {
  const next = new Set($reviewedPins.get())

  if (reviewed) {
    next.add(key)
  } else {
    next.delete(key)
  }

  $reviewedPins.set(next)
}

/** True while the entry's listed inventory describes an older commit than the one it installs and the user
 *  has not confirmed reviewing the change: installs from the catalog wait for that confirmation. */
export function useComponentReviewPending(entry: CatalogEntry): boolean {
  const reviewed = useStore($reviewedPins)
  const key = componentReviewKey(entry)

  return Boolean(key && !reviewed.has(key))
}

/** GitHub's compare view between the listed and the pinned commit; null for other forges. */
function compareUrl(entry: CatalogEntry, from: string): null | string {
  const match = /^https:\/\/github\.com\/([^/\s]+)\/([^/\s#?]+?)(?:\.git)?\/?$/.exec(entry.repo)

  return match ? `https://github.com/${match[1]}/${match[2]}/compare/${from}...${entry.sha}` : null
}

type Preview = { state: 'error' } | { state: 'loading' } | { state: 'ready'; text: string; truncated: boolean }

/** Fetch one instruction file as text, only on request. It is shown, never evaluated or imported. */
async function fetchPreview(url: string): Promise<Preview> {
  try {
    const response = await fetch(url, { credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer' })

    if (!response.ok) {
      return { state: 'error' }
    }

    const text = await response.text()

    return { state: 'ready', text: text.slice(0, PREVIEW_CHARS), truncated: text.length > PREVIEW_CHARS }
  } catch {
    return { state: 'error' }
  }
}

function ComponentFile({ file }: { file: CatalogComponentFile }) {
  const { t } = useI18n()
  const c = t.catalog.components
  const [preview, setPreview] = useState<Preview | null>(null)

  const toggle = () => {
    if (preview) {
      setPreview(null)

      return
    }

    setPreview({ state: 'loading' })
    void fetchPreview(file.previewUrl).then(setPreview)
  }

  return (
    <li className="space-y-1" data-catalog-component-file={file.name}>
      <div className="flex min-w-0 items-center gap-2">
        <span className="min-w-0 truncate font-medium">{file.name}</span>
        {file.path && <code className="min-w-0 truncate text-[0.65rem] text-(--ui-text-tertiary)">{file.path}</code>}
        {file.previewUrl && (
          <Button className="ml-auto shrink-0" onClick={toggle} size="xs" variant="ghost">
            {preview ? c.hidePreview : c.preview}
          </Button>
        )}
      </div>
      {file.summary && <p className="m-0 text-(--ui-text-secondary)">{file.summary}</p>}
      {preview?.state === 'loading' && <p className="m-0 text-(--ui-text-tertiary)">{c.previewLoading}</p>}
      {preview?.state === 'error' && <p className="m-0 text-(--ui-text-tertiary)">{c.previewFailed}</p>}
      {preview?.state === 'ready' && (
        <pre
          className="m-0 max-h-64 overflow-auto whitespace-pre-wrap break-words rounded-md border border-(--ui-stroke-tertiary) bg-(--ui-bg-quaternary) p-2 font-mono text-[0.7rem]"
          data-catalog-component-preview
        >
          {preview.text}
          {preview.truncated ? `\n… ${c.previewTruncated}` : ''}
        </pre>
      )}
    </li>
  )
}

function ComponentKind({
  label,
  files,
  names
}: {
  label: string
  files?: CatalogComponentFile[] | null
  names?: string[] | null
}) {
  const { t } = useI18n()
  const c = t.catalog.components
  const listed = files ?? names
  // Unlisted is unknown: the listing did not say, which is not the same as "has none".
  const state = listed === null || listed === undefined ? 'unknown' : listed.length === 0 ? 'none' : 'listed'

  return (
    <div className="space-y-1" data-catalog-component-kind={label} data-state={state}>
      <div className="flex items-center gap-2">
        <span className="text-xs font-medium">{label}</span>
        {state === 'listed' && <Badge variant="muted">{listed!.length}</Badge>}
        {state === 'none' && <span className="text-(--ui-text-tertiary)">{c.none}</span>}
        {state === 'unknown' && <span className="text-(--ui-text-tertiary)">{c.notListed}</span>}
      </div>
      {files && files.length > 0 && (
        <ul className="m-0 list-none space-y-2 p-0">
          {files.map(file => (
            <ComponentFile file={file} key={`${file.name}:${file.path}`} />
          ))}
        </ul>
      )}
      {names && names.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {names.map(name => (
            <Badge key={name} variant="muted">
              {name}
            </Badge>
          ))}
        </div>
      )}
    </div>
  )
}

/** What a plugin bundles, as its catalog listing declares it: read without downloading or running the plugin. */
export function CatalogComponents({ entry }: { entry: CatalogEntry }) {
  const { t } = useI18n()
  const c = t.catalog.components
  const components = entry.components
  const reviewKey = componentReviewKey(entry)
  const reviewed = !useComponentReviewPending(entry)

  if (!components) {
    return (
      <section className="space-y-2" data-catalog-components="unknown">
        <h4 className="text-xs font-medium">{c.title}</h4>
        <p className="m-0 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{c.unknown}</p>
      </section>
    )
  }

  const compare = compareUrl(entry, components.sha)

  return (
    <section
      className="space-y-3 text-[length:var(--conversation-caption-font-size)]"
      data-catalog-components={components.current ? 'current' : 'outdated'}
    >
      <div className="space-y-1">
        <h4 className="text-xs font-medium">{c.title}</h4>
        <p className="m-0 text-(--ui-text-tertiary)">{c.declared(components.sha.slice(0, 8))}</p>
      </div>
      {!components.current && (
        <Alert data-catalog-components-review="" variant="warning">
          <Codicon name="warning" />
          <AlertTitle>{c.outdatedTitle}</AlertTitle>
          <AlertDescription className="space-y-2">
            <p className="m-0">{c.outdated(components.sha.slice(0, 8), entry.sha.slice(0, 8))}</p>
            {compare && <ExternalLink href={compare}>{c.compare}</ExternalLink>}
            <label className="flex items-center gap-2">
              <input checked={reviewed} onChange={event => reviewKey && setPinReviewed(reviewKey, event.target.checked)} type="checkbox" />
              <span>{c.reviewedPin(entry.sha.slice(0, 8))}</span>
            </label>
          </AlertDescription>
        </Alert>
      )}
      <ComponentKind files={components.skills} label={c.skills} />
      <ComponentKind label={t.catalog.hooks} names={components.hooks} />
      <ComponentKind label={c.mcpServers} names={components.mcpServers} />
      <ComponentKind files={components.rules} label={c.rules} />
    </section>
  )
}
