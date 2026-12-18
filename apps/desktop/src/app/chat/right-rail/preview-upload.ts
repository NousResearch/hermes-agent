/**
 * PREVIEW UPLOAD — `drive_preview action=upload`: put a file the person staged into a file input
 * of the in-app Browser's page.
 *
 * The agent names only a staged id. The main process owns the staging list and re-reads the file
 * on every attempt; it releases bytes only for a fresh consent bound to their sha256, size and the
 * page's origin. This module asks the person (in-app dialog), then sets the input's files in ONE
 * guest script that first checks the page is still on the approved origin, so a navigation between
 * the yes and the transfer sends nothing.
 */

import type { PreviewActResult } from '@/lib/preview-act/act-in-page'
import { askPreviewUploadConsent } from '@/store/preview-upload-consent'

import type { PreviewScriptRunner } from './preview-script-runner'

export interface UploadAction {
  file?: string
  ref?: string
  selector?: string
}

const NOT_AVAILABLE = 'This Desktop build cannot upload files from the in-app browser.'

const HOW_TO_STAGE =
  'Ask the person to stage it: Browser bar ··· menu → "Stage a file for upload…". You cannot pick files yourself.'

/** Stay inside the tool bridge's deadline; the dialog stays up after this. */
const CONSENT_WAIT_MS = 35_000

const waitMs = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/** Max attempts at one upload: the first asks, the second sends (or asks again if something moved). */
const ROUNDS = 3

function bridge(): NonNullable<Window['hermesDesktop']['previewUploads']> | null {
  return window.hermesDesktop?.previewUploads ?? null
}

/** In-page: resolve the target like every other verb, refuse a different origin, set its files. */
function buildSetFilesScript(action: UploadAction, origin: string, name: string, data: string): string {
  return `(function () {
  var holder = window.__hermesActHolder || {};
  var ref = ${JSON.stringify(action.ref || '')};
  var selector = ${JSON.stringify(action.selector || '')};
  if (location.origin !== ${JSON.stringify(origin)}) {
    return JSON.stringify({ success: false, error: 'The page moved to ' + location.origin + ' before the file was sent, so nothing was uploaded. Try again; the person will be asked about the new site.' });
  }
  var el = null;
  if (ref) {
    var bound = (holder.book || []).filter(function (e) { return e.ref === ref; })[0];
    el = bound && document.contains(bound.el) ? bound.el : null;
    if (!el) return JSON.stringify({ success: false, error: 'Unknown or stale element ' + ref + '. Call elements again.' });
  } else {
    try { el = document.querySelector(selector); } catch (e) { el = null; }
    if (!el) return JSON.stringify({ success: false, error: 'No element matches ' + selector + '.' });
  }
  if (!(el instanceof HTMLInputElement) || el.type !== 'file') {
    return JSON.stringify({ success: false, error: 'That element is not a file input.' });
  }
  var raw = atob(${JSON.stringify(data)});
  var bytes = new Uint8Array(raw.length);
  for (var i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  var dt = new DataTransfer();
  dt.items.add(new File([bytes], ${JSON.stringify(name)}));
  el.files = dt.files;
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return JSON.stringify({ success: true, acted: 'put ' + ${JSON.stringify(name)} + ' into the file input', url: location.href });
})()`
}

async function listStaged(api: NonNullable<ReturnType<typeof bridge>>): Promise<PreviewActResult> {
  const staged = await api.list()

  if (!staged.length) {
    return { note: `Nothing is staged. ${HOW_TO_STAGE}`, success: true }
  }

  const rows = staged.map(f => `${f.id}: ${f.name} (${f.size} bytes, ${Math.ceil(f.expiresInS / 60)} min left)`)

  return { note: `Staged files (pass file=<id>):\n${rows.join('\n')}`, success: true }
}

async function pageUrl(run: PreviewScriptRunner): Promise<string> {
  const href = await run('location.href')

  return typeof href === 'string' ? href : ''
}

export async function uploadIntoPreview(action: UploadAction, run: PreviewScriptRunner): Promise<PreviewActResult> {
  const api = bridge()

  if (!api) {
    return { error: NOT_AVAILABLE, success: false }
  }

  if (!action.file) {
    return listStaged(api)
  }

  for (let round = 0; round < ROUNDS; round++) {
    // Read the page's address on every round: a navigation while the person decided is a new site.
    const prepared = await api.prepare(action.file, await pageUrl(run))

    switch (prepared.status) {
      case 'unknown':
        return { error: `${action.file} is not a staged file (or it expired). ${HOW_TO_STAGE}`, success: false }
      case 'bad-origin':
        return { error: 'Files are only uploaded to http(s) web pages.', success: false }
      case 'changed':
        return {
          error: `${prepared.name} changed on disk after it was staged, so it was removed. The person must stage it again.`,
          success: false
        }
      case 'consent': {
        const { token } = prepared.request
        // The answer is recorded whenever the person gives it, even after this call stopped waiting.
        const answered = askPreviewUploadConsent(prepared.request).then(async ok => (await api.answer(token, ok), ok))
        const approved = await Promise.race([answered, waitMs(CONSENT_WAIT_MS).then(() => null)])

        if (approved === null) {
          return {
            note: `Waiting for the person to approve sending ${prepared.request.name} to ${prepared.request.origin}. Call upload again once they answer.`,
            success: false
          }
        }

        if (!approved) {
          return {
            error: `The person declined to send ${prepared.request.name} to ${prepared.request.origin}.`,
            success: false
          }
        }

        continue
      }

      case 'ready': {
        const raw = await run(buildSetFilesScript(action, prepared.origin, prepared.name, prepared.data))

        return typeof raw === 'string'
          ? (JSON.parse(raw) as PreviewActResult)
          : { error: 'The page did not answer.', success: false }
      }
    }
  }

  return { error: 'The file or the page kept changing, so nothing was uploaded.', success: false }
}
