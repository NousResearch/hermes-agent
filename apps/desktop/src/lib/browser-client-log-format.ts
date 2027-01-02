/**
 * Passive, side-effect-free argument formatting for browser Webapp client logs.
 *
 * Inspects own property descriptors without invoking custom getters, masks
 * sensitive object keys and `[header, value]` tuples before stringification,
 * and applies WHATWG console `%s`/`%d`/`%i`/`%f`/`%o`/`%O`/`%c`/`%%`
 * substitutions before redaction so credentials stay paired with their labels.
 */
import { BROWSER_LOG_REDACTED, isSensitiveObjectKey } from './browser-client-log-redaction'

const MAX_ARG_CHARS = 1_000
const MAX_FORMAT_DEPTH = 3
const MAX_OBJECT_KEYS = 20
const CONSOLE_FORMAT_SPEC_RE = /%([%sdifoOc])/g

type DescriptorRead =
  | { kind: 'accessor'; enumerable: boolean }
  | { kind: 'missing' }
  | { kind: 'unreadable' }
  | { kind: 'value'; enumerable: boolean; value: unknown }

function readOwnDescriptor(target: object, key: PropertyKey): DescriptorRead {
  try {
    const desc = Object.getOwnPropertyDescriptor(target, key)

    if (!desc) {
      return { kind: 'missing' }
    }

    if (!('value' in desc)) {
      return { enumerable: Boolean(desc.enumerable), kind: 'accessor' }
    }

    return { enumerable: Boolean(desc.enumerable), kind: 'value', value: desc.value }
  } catch {
    return { kind: 'unreadable' }
  }
}

function formatObjectPropertyValue(key: string, prop: unknown, depth: number, seen: WeakSet<object>): string {
  if (isSensitiveObjectKey(key) && prop !== null && prop !== undefined && typeof prop !== 'boolean') {
    return BROWSER_LOG_REDACTED
  }

  return formatUnknown(prop, depth + 1, seen)
}

function formatDescriptorValue(read: DescriptorRead, key: string | null, depth: number, seen: WeakSet<object>): string {
  if (read.kind === 'unreadable') {
    return '[unreadable]'
  }

  if (read.kind === 'accessor') {
    return key && isSensitiveObjectKey(key) ? BROWSER_LOG_REDACTED : '[Getter]'
  }

  if (read.kind === 'missing') {
    return 'undefined'
  }

  return key ? formatObjectPropertyValue(key, read.value, depth, seen) : formatUnknown(read.value, depth + 1, seen)
}

function formatArray(value: readonly unknown[], depth: number, seen: WeakSet<object>): string {
  if (value.length === 2) {
    const first = readOwnDescriptor(value, 0)

    if (first.kind === 'value' && typeof first.value === 'string' && isSensitiveObjectKey(first.value)) {
      const second = readOwnDescriptor(value, 1)

      return `[${first.value}, ${formatDescriptorValue(second, first.value, depth, seen)}]`
    }
  }

  const limit = Math.min(value.length, MAX_OBJECT_KEYS)
  const items: string[] = []

  for (let i = 0; i < limit; i += 1) {
    items.push(formatDescriptorValue(readOwnDescriptor(value, i), null, depth, seen))
  }

  if (value.length > MAX_OBJECT_KEYS) {
    items.push(`…+${value.length - MAX_OBJECT_KEYS}`)
  }

  return `[${items.join(', ')}]`
}

function readUrlHref(value: URL): string {
  try {
    const getter = Object.getOwnPropertyDescriptor(URL.prototype, 'href')?.get

    if (getter) {
      const href = getter.call(value)

      if (typeof href === 'string') {
        return href
      }
    }
  } catch {
    // Fall through to safe placeholder if brand check fails.
  }

  return '[URL]'
}

function safeSerializeObject(value: object, depth: number, seen: WeakSet<object>): string {
  if (value instanceof URL) {
    return readUrlHref(value)
  }

  if (ArrayBuffer.isView(value)) {
    return '[ArrayBufferView]'
  }

  if (value instanceof ArrayBuffer) {
    return '[ArrayBuffer]'
  }

  if (seen.has(value)) {
    return '[Circular]'
  }

  if (depth >= MAX_FORMAT_DEPTH) {
    return Array.isArray(value) ? '[Array]' : '[Object]'
  }

  seen.add(value)

  try {
    if (Array.isArray(value)) {
      return formatArray(value, depth, seen)
    }

    const names = Object.getOwnPropertyNames(value)
    const parts: string[] = []
    let inspected = 0

    for (const key of names) {
      if (parts.length >= MAX_OBJECT_KEYS || inspected >= MAX_OBJECT_KEYS * 5) {
        parts.push('…')
        break
      }

      inspected += 1
      const read = readOwnDescriptor(value, key)

      if (read.kind === 'missing') {
        continue
      }

      if (read.kind !== 'unreadable' && !read.enumerable) {
        continue
      }

      parts.push(`${key}: ${formatDescriptorValue(read, key, depth, seen)}`)
    }

    return `{${parts.join(', ')}}`
  } catch {
    return '[unserializable]'
  } finally {
    seen.delete(value)
  }
}

let cachedNativeErrorStackGetter: (() => unknown) | null | undefined

function getNativeErrorStackGetter(): (() => unknown) | null {
  if (cachedNativeErrorStackGetter !== undefined) {
    return cachedNativeErrorStackGetter
  }

  try {
    const sample = new Error('probe')
    cachedNativeErrorStackGetter =
      Object.getOwnPropertyDescriptor(sample, 'stack')?.get ??
      Object.getOwnPropertyDescriptor(Error.prototype, 'stack')?.get ??
      null
  } catch {
    cachedNativeErrorStackGetter = null
  }

  return cachedNativeErrorStackGetter
}

function readErrorStringField(target: object, key: 'message' | 'name'): { isAccessor: boolean; value: string } {
  let current: object | null = target

  for (let hop = 0; current && hop < 8; hop += 1) {
    let desc: PropertyDescriptor | undefined

    try {
      desc = Object.getOwnPropertyDescriptor(current, key)
    } catch {
      return { isAccessor: true, value: '' }
    }

    if (desc) {
      if (!('value' in desc)) {
        return { isAccessor: true, value: '' }
      }

      return { isAccessor: false, value: typeof desc.value === 'string' ? desc.value : '' }
    }

    try {
      current = Object.getPrototypeOf(current) as object | null
    } catch {
      return { isAccessor: true, value: '' }
    }
  }

  return { isAccessor: false, value: '' }
}

function readErrorStack(target: object, canInvokeNativeStack: boolean): string {
  let current: object | null = target

  for (let hop = 0; current && hop < 8; hop += 1) {
    let desc: PropertyDescriptor | undefined

    try {
      desc = Object.getOwnPropertyDescriptor(current, 'stack')
    } catch {
      return ''
    }

    if (desc) {
      if ('value' in desc) {
        return typeof desc.value === 'string' ? desc.value : ''
      }

      if (!canInvokeNativeStack || !desc.get) {
        return ''
      }

      const nativeGetter = getNativeErrorStackGetter()

      if (!nativeGetter || desc.get !== nativeGetter) {
        return ''
      }

      try {
        const raw = desc.get.call(target)

        return typeof raw === 'string' ? raw : ''
      } catch {
        return ''
      }
    }

    try {
      current = Object.getPrototypeOf(current) as object | null
    } catch {
      return ''
    }
  }

  return ''
}

function formatThrowableWithCause(
  target: object,
  name: string,
  message: string,
  canInvokeNativeStack: boolean,
  depth: number,
  seen: WeakSet<object>
): string {
  const header = message ? `${name}: ${message}` : name
  const rawStack = readErrorStack(target, canInvokeNativeStack)
  const stack = rawStack.trim() ? rawStack.trim() : header
  const base = !message || stack.includes(message) ? stack : `${header}\n${stack}`

  if (depth < MAX_FORMAT_DEPTH) {
    const cause = readOwnDescriptor(target, 'cause')

    if (cause.kind === 'value' && cause.value !== undefined) {
      return `${base} [cause: ${formatUnknown(cause.value, depth + 1, seen)}]`
    }

    if (cause.kind === 'accessor') {
      return `${base} [cause: [Getter]]`
    }
  }

  return base
}

function formatError(error: Error, depth: number, seen: WeakSet<object>): string {
  const nameRead = readErrorStringField(error, 'name')
  const messageRead = readErrorStringField(error, 'message')

  return formatThrowableWithCause(
    error,
    nameRead.value || 'Error',
    messageRead.value,
    !nameRead.isAccessor && !messageRead.isAccessor,
    depth,
    seen
  )
}

function readDomExceptionField(value: DOMException, key: 'message' | 'name'): string {
  try {
    const getter = Object.getOwnPropertyDescriptor(DOMException.prototype, key)?.get

    if (getter) {
      const raw = getter.call(value)

      return typeof raw === 'string' ? raw : ''
    }
  } catch {
    return ''
  }

  return ''
}

function formatDomException(value: DOMException, depth: number, seen: WeakSet<object>): string {
  const name = readDomExceptionField(value, 'name') || 'DOMException'
  const message = readDomExceptionField(value, 'message')

  // Keep branded name/message and read only a data-valued stack so a DOMException subclass
  // with inherited name/message getters cannot fire during lazy stack materialization.
  return formatThrowableWithCause(value, name, message, false, depth, seen)
}

export function formatUnknown(value: unknown, depth = 0, seen = new WeakSet<object>()): string {
  if (typeof value === 'string') {
    return value
  }

  if (value === null || value === undefined || typeof value === 'number' || typeof value === 'boolean') {
    return String(value)
  }

  if (typeof value === 'bigint' || typeof value === 'symbol' || typeof value === 'function') {
    return typeof value === 'function' ? `[Function ${value.name || 'anonymous'}]` : String(value)
  }

  if (typeof DOMException !== 'undefined' && value instanceof DOMException) {
    return formatDomException(value, depth, seen)
  }

  if (value instanceof Error) {
    return formatError(value, depth, seen)
  }

  if (typeof value === 'object') {
    return safeSerializeObject(value, depth, seen)
  }

  return '[unknown]'
}

function safeFormatArg(arg: unknown): string {
  let text: string

  try {
    text = formatUnknown(arg)
  } catch {
    text = '[unserializable]'
  }

  // Bound per-argument length generously so redaction still sees whole tokens before final clamping.
  return text.length > MAX_ARG_CHARS * 3 ? text.slice(0, MAX_ARG_CHARS * 3) : text
}

function formatConsoleNumber(arg: unknown, integer: boolean): string {
  if (typeof arg !== 'number' && typeof arg !== 'bigint' && typeof arg !== 'string' && typeof arg !== 'boolean') {
    return 'NaN'
  }

  const num = Number(arg)

  if (!Number.isFinite(num)) {
    return String(num)
  }

  return integer ? String(Math.trunc(num)) : String(num)
}

function applyConsoleFormatString(
  template: string,
  args: readonly unknown[]
): { formatted: string; nextIndex: number } {
  let nextIndex = 1
  const formatted = template.replace(CONSOLE_FORMAT_SPEC_RE, (spec, code: string) => {
    if (code === '%') {
      return '%'
    }

    if (nextIndex >= args.length) {
      return spec
    }

    const value = args[nextIndex]
    nextIndex += 1

    if (code === 'c') {
      return ''
    }

    if (code === 'd' || code === 'i') {
      return formatConsoleNumber(value, true)
    }

    if (code === 'f') {
      return formatConsoleNumber(value, false)
    }

    return safeFormatArg(value)
  })

  return { formatted, nextIndex }
}

export function formatConsoleArgs(args: readonly unknown[]): string {
  if (args.length === 0) {
    return ''
  }

  const parts: string[] = []
  let startIndex = 0

  if (args.length > 1 && typeof args[0] === 'string' && args[0].includes('%')) {
    const templateTruncated = args[0].length > MAX_ARG_CHARS * 3
    const template = templateTruncated ? args[0].slice(0, MAX_ARG_CHARS * 3) : args[0]
    const { formatted, nextIndex } = applyConsoleFormatString(template, args)

    if (formatted) {
      parts.push(formatted)
    }

    // Drop trailing arguments when the format template was truncated so credentials whose
    // label/placeholder fell beyond the cutoff cannot be appended unlabelled.
    startIndex = templateTruncated ? args.length : nextIndex
  }

  for (let i = startIndex; i < args.length; i += 1) {
    const text = safeFormatArg(args[i])

    if (text) {
      parts.push(text)
    }
  }

  return parts.join(' ').trim()
}

export function formatWindowErrorEvent(event: Event): string {
  const errEvent = event as ErrorEvent

  if (errEvent.error instanceof Error) {
    return formatUnknown(errEvent.error)
  }

  const loc = errEvent.filename
    ? ` (${errEvent.filename}:${String(errEvent.lineno ?? 0)}:${String(errEvent.colno ?? 0)})`
    : ''

  return `${String(errEvent.message || 'Uncaught error')}${loc}`
}
