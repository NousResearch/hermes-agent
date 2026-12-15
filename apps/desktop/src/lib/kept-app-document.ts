/**
 * The document a kept app runs as: the kept page plus what its owner allowed, injected ahead of
 * every script the page carries.
 *
 * - Internet off: a Content-Security-Policy that blocks every network fetch, script and font load
 *   from outside the page. A page cannot loosen it: a second policy only narrows the first.
 * - Saved entries: the frame is sandboxed without same-origin, where `localStorage` throws. A
 *   stand-in `localStorage` seeded with the app's saved entries replaces it; a stateful app posts
 *   every change to the host (tagged with this frame's channel), a static app keeps changes for the
 *   open only.
 */

export const KEPT_APP_MESSAGE = 'hermes-kept-app-entries'

export const OFFLINE_POLICY = [
  "default-src 'none'",
  "script-src 'unsafe-inline'",
  "style-src 'unsafe-inline'",
  'img-src data: blob:',
  'font-src data:',
  'media-src data: blob:',
  "connect-src 'none'",
  "form-action 'none'"
].join('; ')

export interface KeptAppDocumentOptions {
  channel: string
  entries: Record<string, string>
  network: boolean
  stateful: boolean
}

/** Wrap an HTML fragment in a minimal document shell; full documents pass through untouched. */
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

// `</` inside an inline script would end it early; JSON never needs the raw form.
const scriptJson = (value: unknown) => JSON.stringify(value).replace(/</g, '\\u003c')

function storageShim({ channel, entries, stateful }: KeptAppDocumentOptions): string {
  return `<script>(function(){
var data=${scriptJson(entries)},channel=${scriptJson(channel)},stateful=${stateful ? 'true' : 'false'};
function post(){if(stateful){parent.postMessage({type:${scriptJson(KEPT_APP_MESSAGE)},channel:channel,entries:Object.assign({},data)},'*')}}
var store={
getItem:function(k){k=String(k);return Object.prototype.hasOwnProperty.call(data,k)?data[k]:null},
setItem:function(k,v){data[String(k)]=String(v);post()},
removeItem:function(k){delete data[String(k)];post()},
clear:function(){data={};post()},
key:function(i){var keys=Object.keys(data);return i<keys.length?keys[i]:null}};
Object.defineProperty(store,'length',{get:function(){return Object.keys(data).length}});
Object.defineProperty(window,'localStorage',{configurable:true,get:function(){return store}});
})();</script>`
}

/** The kept page as the frame's `srcdoc`, with the owner's consents in force before it runs. */
export function composeKeptAppDocument(html: string, options: KeptAppDocumentOptions): string {
  const head = [
    options.network ? '' : `<meta http-equiv="Content-Security-Policy" content="${OFFLINE_POLICY}">`,
    storageShim(options)
  ].join('')

  const document = composeArtifactHtml(html)
  const headOpen = /<head(\s[^>]*)?>/i.exec(document)

  if (headOpen) {
    const at = headOpen.index + headOpen[0].length

    return document.slice(0, at) + head + document.slice(at)
  }

  const htmlOpen = /<html(\s[^>]*)?>/i.exec(document)
  const at = htmlOpen ? htmlOpen.index + htmlOpen[0].length : 0

  return `${document.slice(0, at)}<head>${head}</head>${document.slice(at)}`
}

/** A message from a kept app's frame carrying its full set of entries, or null for anything else. */
export function readKeptAppEntries(data: unknown, channel: string): null | Record<string, string> {
  if (!data || typeof data !== 'object') {
    return null
  }

  const message = data as { channel?: unknown; entries?: unknown; type?: unknown }

  if (message.type !== KEPT_APP_MESSAGE || message.channel !== channel) {
    return null
  }

  if (!message.entries || typeof message.entries !== 'object') {
    return null
  }

  const entries = Object.entries(message.entries as Record<string, unknown>)

  return entries.every(([, value]) => typeof value === 'string')
    ? (Object.fromEntries(entries) as Record<string, string>)
    : null
}
