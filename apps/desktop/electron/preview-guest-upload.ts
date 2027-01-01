import { createHash } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { lstat } from 'node:fs/promises'
import path from 'node:path'
import { pipeline } from 'node:stream/promises'

import type { WebContents } from 'electron'

import { requirePreviewGuest } from './preview-guest-frames'
import type { PreviewUploadRequest, PreviewUploadResult } from './preview-guest-upload-types'

interface ChooserOpened {
  /** Missing when the page opened files without an `<input type="file">`. */
  backendNodeId?: number
  frameId: string
  mode: 'selectMultiple' | 'selectSingle'
}

interface FrameTree {
  childFrames?: FrameTree[]
  frame: { id: string; securityOrigin: string }
}

type Send = (method: string, params?: object) => Promise<any>

/** A page may open its chooser only while the click still counts as the user's, which Chromium ends after 5 s. */
const CHOOSER_WAIT_MS = 5_000

/** Where the act engine's `locate` left the element (act-in-page.ts). */
const AIMED = 'window.__hermesActHolder?.aimed'

/** Nothing was given to the page. The message is for the agent. */
class Refused extends Error {}

async function identityOf(file: string): Promise<null | string> {
  const stat = await lstat(file, { bigint: true }).catch(() => null)

  return stat?.isFile() ? [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].join(':') : null
}

/** The identity of a file whose bytes are still the approved ones. */
async function verify({ path: file, sha256 }: PreviewUploadRequest['files'][number]): Promise<string> {
  const identity = path.isAbsolute(file) ? await identityOf(file) : null

  if (!identity) {
    throw new Refused(
      `${path.basename(file)} is not a file on the computer that shows this page. Nothing was uploaded.`
    )
  }

  const hash = createHash('sha256')
  await pipeline(createReadStream(file), hash)

  if (hash.digest('hex') !== sha256) {
    throw new Refused(`${path.basename(file)} changed after it was approved. Nothing was uploaded.`)
  }

  return identity
}

const originOfFrame = ({ childFrames = [], frame }: FrameTree, id: string): string | undefined =>
  frame.id === id ? frame.securityOrigin : childFrames.map(child => originOfFrame(child, id)).find(Boolean)

/** Click the element, and answer with the file input its page opens the chooser for. The chooser stays closed. */
async function inputBehind(guest: WebContents, send: Send, objectId: string, origin: string) {
  const { promise, resolve } = Promise.withResolvers<ChooserOpened | null>()

  const onMessage = (_event: unknown, method: string, params: unknown) => {
    if (method === 'Page.fileChooserOpened') {
      resolve(params as ChooserOpened)
    }
  }

  const timer = setTimeout(() => resolve(null), CHOOSER_WAIT_MS)
  guest.debugger.on('message', onMessage)

  try {
    await send('Page.enable')
    await send('Page.setInterceptFileChooserDialog', { enabled: true })
    // Not awaited: a click handler may never return, and the chooser is the answer.
    send('Runtime.callFunctionOn', {
      functionDeclaration: 'function () { this.click() }',
      objectId,
      userGesture: true
    }).catch(() => resolve(null))

    const opened = await promise

    if (!opened?.backendNodeId) {
      throw new Refused(
        opened
          ? 'This page does not take files through a file field, so nothing was uploaded.'
          : 'That element is not a file field, and clicking it did not ask for a file.'
      )
    }

    const { frameTree } = await send('Page.getFrameTree')

    if (originOfFrame(frameTree, opened.frameId) !== origin) {
      throw new Refused('The file field belongs to another site embedded in the page. Nothing was uploaded.')
    }

    return { backendNodeId: opened.backendNodeId, multiple: opened.mode === 'selectMultiple' }
  } finally {
    clearTimeout(timer)
    guest.debugger.removeListener('message', onMessage)
  }
}

async function inputFor(guest: WebContents, send: Send, origin: string) {
  const { result } = await send('Runtime.evaluate', { expression: AIMED })

  if (result.subtype !== 'node') {
    throw new Refused('The element is no longer on the page. Call elements again.')
  }

  const { node } = await send('DOM.describeNode', { objectId: result.objectId })
  const attributes: string[] = node.attributes ?? []
  const names = attributes.filter((_value, index) => index % 2 === 0)

  return node.localName === 'input' && attributes[names.indexOf('type') * 2 + 1]?.toLowerCase() === 'file'
    ? { backendNodeId: node.backendNodeId as number, multiple: names.includes('multiple') }
    : inputBehind(guest, send, result.objectId, origin)
}

/**
 * Give approved files to the file field that the act engine located in a preview guest, or to the one its
 * page opens from the located button. No file dialog, no key press, no focus: this also works on a page
 * nobody is looking at. Only the window that owns the guest may ask.
 */
export async function uploadIntoPreviewGuest(
  owner: WebContents,
  candidate: undefined | WebContents,
  { files, origin }: PreviewUploadRequest
): Promise<PreviewUploadResult> {
  const guest = requirePreviewGuest(owner, candidate)

  const requireSite = () => {
    if (guest.mainFrame.origin !== origin) {
      throw new Refused(`The page is no longer on ${origin}. Nothing was uploaded.`)
    }
  }

  if (guest.debugger.isAttached()) {
    return { error: 'Another upload is still running on this page.' }
  }

  try {
    guest.debugger.attach('1.3')
    const send: Send = (method, params) => guest.debugger.sendCommand(method, params)
    const identities = await Promise.all(files.map(verify))
    requireSite()
    const { backendNodeId, multiple } = await inputFor(guest, send, origin)

    if (files.length > 1 && !multiple) {
      throw new Refused('This file field takes one file at a time. Nothing was uploaded.')
    }

    const now = await Promise.all(files.map(file => identityOf(file.path)))

    if (now.some((identity, index) => identity !== identities[index])) {
      throw new Refused('A file changed during the upload. Nothing was uploaded.')
    }

    // Last, with nothing awaited in between. A page that leaves after this takes the node with it.
    requireSite()
    await send('DOM.setFileInputFiles', { backendNodeId, files: files.map(file => file.path) })

    return {}
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error)

    return { error: error instanceof Refused ? reason : `The page did not take the files: ${reason}` }
  } finally {
    // Detaching also ends the chooser interception.
    if (!guest.isDestroyed() && guest.debugger.isAttached()) {
      guest.debugger.detach()
    }
  }
}
