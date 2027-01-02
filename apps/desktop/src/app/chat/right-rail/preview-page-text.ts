/**
 * What a page read answers with: the page's own text, then a labelled section
 * for every frame on it. This renderer can only run scripts in the guest's top
 * frame, which reaches frames of the same site; the frames of other sites are
 * read through the main process, with the same script and so the same masking.
 */

import { type FrameStep, type PageTextPart, pageTextSource } from '@/lib/preview-act/page-text'

import { type PreviewDriveGuest, runPreviewGuestScript } from './preview-drive-channels'

/** How deep frames of other sites may nest inside one another. */
const MAX_SITES_DEEP = 4

/** Read a list the page handed over: a page can replace what the script uses. */
function partsOf(raw: unknown): PageTextPart[] {
  return Array.isArray(raw)
    ? raw.filter(part => typeof part === 'string' || (part && Array.isArray(part.steps) && part.steps.length <= 32))
    : []
}

async function sectionsOf(
  guest: PreviewDriveGuest,
  parts: PageTextPart[],
  above: FrameStep[],
  depth: number,
  signal: AbortSignal
): Promise<string[]> {
  const sections = parts.map(async part => {
    if (typeof part === 'string') {
      return [part]
    }

    // No hops: a frame the browser does not number, so main cannot find it.
    const steps = part.steps.length ? [...above, ...part.steps] : null
    const readFrame = window.hermesDesktop?.readPreviewGuestFrame

    const found =
      steps && depth < MAX_SITES_DEEP && !signal.aborted && readFrame && guest.getWebContentsId
        ? await readFrame(guest.getWebContentsId(), steps, pageTextSource()).catch(() => null)
        : null

    const site = found?.site || String(part.site || '') || 'an isolated page'

    if (!found) {
      return [`[Frame from another site, ${site}: could not be read]`]
    }

    const inner = await sectionsOf(guest, partsOf(found.parts), steps!, depth + 1, signal)

    return [`[Frame from another site, ${site}. Its controls cannot be used from here.]`, ...inner]
  })

  return (await Promise.all(sections)).flat()
}

/** Which page this is, and which load of it. */
const PAGE = "location.origin + location.pathname + location.search + ' ' + performance.timeOrigin"

export async function readPreviewPageText(guest: PreviewDriveGuest, signal: AbortSignal): Promise<string> {
  const read = `({ page: ${PAGE}, parts: ${pageTextSource()} })`
  const top = (await runPreviewGuestScript(guest, read, signal)) as null | { page?: unknown; parts?: unknown }
  const parts = partsOf(top?.parts)
  const sections = await sectionsOf(guest, parts, [], 0, signal)

  // Frames of other sites are read one trip later. If the page moved on in
  // between, their text and the address reported belong to another page.
  if (
    parts.some(part => typeof part !== 'string') &&
    (await runPreviewGuestScript(guest, PAGE, signal)) !== top?.page
  ) {
    throw new Error('The page changed while it was being read. Read it again.')
  }

  return sections.join('\n\n')
}
