import { connectionScoped, profileScoped } from '@/api/client'
import { getHostedArtifactsStatus, publishHostedArtifact } from '@/api/hosted-artifacts'
import type { ArtifactRecord, ArtifactVersion } from '@/store/artifacts'
import { type PublishedArtifact, recordPublishedArtifact } from '@/store/published-artifacts'

/**
 * Saving a page made in a chat (a local artifact) to the user's Nous hosted artifacts. Nothing here runs
 * on its own: the user's click on Share (then Save or Copy link) or Save update is the consent.
 */

const HOSTED_TITLE_MAX_CHARS = 200

/** Wrap an HTML fragment in a minimal document shell; full documents pass
 *  through untouched. Keeps generated fragments (no <html>/<body>) rendering
 *  with sane defaults instead of quirks-mode soup. */
export function composeArtifactHtml(content: string): string {
  if (/<html[\s>]|<!doctype\s+html/i.test(content)) {
    return content
  }

  return [
    '<!doctype html>',
    '<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
    '<style>body{margin:0;font-family:system-ui,sans-serif}</style></head><body>',
    content,
    '</body></html>'
  ].join('\n')
}

// The hosted artifacts answer is per profile's account and changes rarely: ask once per few minutes,
// not per card. A "no" is kept only briefly, so signing in (or getting access) shows Share on the next
// page rather than minutes later. A failed read hides Share; the backend refuses a publish anyway.
const HOSTED_STATUS_TTL_MS = 5 * 60_000
const HOSTED_STATUS_NO_TTL_MS = 30_000
const hostedStatus = new Map<string, { at: number; available: Promise<boolean>; ttl: number }>()

/** Whether this desktop's account may save pages (signed in to the Nous Portal with artifacts access). */
export function hostedArtifactsAvailable(): Promise<boolean> {
  // The scope the status request goes to (the ambient connection and profile).
  const key = `${connectionScoped().connectionId ?? ''}::${profileScoped().profile ?? 'default'}`
  const cached = hostedStatus.get(key)

  if (cached && Date.now() - cached.at <= cached.ttl) {
    return cached.available
  }

  const entry = { at: Date.now(), available: Promise.resolve(false), ttl: HOSTED_STATUS_TTL_MS }

  entry.available = getHostedArtifactsStatus()
    .then(status => status.available === true)
    .catch(() => false)
    .then(ok => {
      entry.ttl = ok ? HOSTED_STATUS_TTL_MS : HOSTED_STATUS_NO_TTL_MS

      return ok
    })
  hostedStatus.set(key, entry)

  return entry.available
}

/** Test seam: forget the cached hosted artifacts answers. */
export function resetHostedArtifactsStatus(): void {
  hostedStatus.clear()
}

/** Upload this version: a new hosted artifact, or a new version of the one it is published as. */
export async function publishArtifactVersion(
  record: ArtifactRecord,
  version: ArtifactVersion,
  published: PublishedArtifact | undefined
): Promise<PublishedArtifact> {
  const result = await publishHostedArtifact({
    title: record.title.slice(0, HOSTED_TITLE_MAX_CHARS),
    html: composeArtifactHtml(version.content),
    ...(published ? { artifact_id: published.hostedId, base_version: published.version } : {})
  })

  if (!result.ok) {
    throw new Error(result.error)
  }

  const saved = {
    hash: version.hash,
    hostedId: result.id,
    publishedAt: Date.now(),
    version: result.version,
    viewerUrl: result.viewer_url
  }

  recordPublishedArtifact(record.id, saved)

  return saved
}
