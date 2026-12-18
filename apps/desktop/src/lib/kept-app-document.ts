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

// Storage semantics, not a plain object: methods plus named entries (`localStorage.books = …`,
// `localStorage.books`, `delete localStorage.books`, `Object.keys(localStorage)`), all backed by
// one `data` map that a stateful app posts to the host on every change.
function storageShim({ channel, entries, stateful }: KeptAppDocumentOptions): string {
  return `<script>(function(){
var data=${scriptJson(entries)},channel=${scriptJson(channel)},stateful=${stateful ? 'true' : 'false'};
var own=function(k){return Object.prototype.hasOwnProperty.call(data,k)};
function post(){if(stateful){parent.postMessage({type:${scriptJson(KEPT_APP_MESSAGE)},channel:channel,entries:Object.assign({},data)},'*')}}
var api={
getItem:function(k){k=String(k);return own(k)?data[k]:null},
setItem:function(k,v){data[String(k)]=String(v);post()},
removeItem:function(k){delete data[String(k)];post()},
clear:function(){data={};post()},
key:function(i){var keys=Object.keys(data);return i<keys.length?keys[i]:null}};
var reserved=function(k){return k==='length'||Object.prototype.hasOwnProperty.call(api,k)};
var store=new Proxy({},{
get:function(t,k){if(typeof k!=='string')return undefined;if(k==='length')return Object.keys(data).length;if(reserved(k))return api[k];return own(k)?data[k]:undefined},
set:function(t,k,v){if(typeof k==='string'&&!reserved(k)){data[k]=String(v);post()}return true},
deleteProperty:function(t,k){if(typeof k==='string'&&own(k)){delete data[k];post()}return true},
has:function(t,k){return typeof k==='string'&&(own(k)||reserved(k))},
ownKeys:function(){return Object.keys(data)},
getOwnPropertyDescriptor:function(t,k){return own(String(k))?{configurable:true,enumerable:true,writable:true,value:data[k]}:undefined}});
Object.defineProperty(window,'localStorage',{configurable:true,get:function(){return store}});
})();</script>`
}

/**
 * The kept page as the frame's `srcdoc`, with the owner's consents in force before it runs.
 *
 * The policy and the storage stand-in go in a head this function writes itself, ahead of every
 * byte of the page, rather than at an insertion point found in the page's markup (a commented-out
 * `<head>` or a script before the head would otherwise run first). The page's own doctype, `<html>`
 * and `<head>` tags that follow are parsed into this document as HTML does for any repeat: its head
 * elements still apply, its scripts run after ours.
 */
export function composeKeptAppDocument(html: string, options: KeptAppDocumentOptions): string {
  const policy = options.network ? '' : `<meta http-equiv="Content-Security-Policy" content="${OFFLINE_POLICY}">`

  return `<!doctype html><html><head>${policy}${storageShim(options)}</head>${composeArtifactHtml(html)}`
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
