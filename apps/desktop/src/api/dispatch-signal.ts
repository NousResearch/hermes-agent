// Carry a pre-send check through the same routes as an ordinary request signal.
// Do not abort an in-flight request: a late session.create reply still needs cleanup.
const guards = new WeakMap<AbortSignal, () => boolean>()

export function dispatchSignal(isSettled?: () => boolean): AbortSignal | undefined {
  if (!isSettled) {
    return undefined
  }

  const { signal } = new AbortController()
  guards.set(signal, isSettled)

  return signal
}

export function checkDispatch(signal?: AbortSignal): void {
  if (signal && guards.get(signal)?.()) {
    throw new DOMException('The confirmed request expired before dispatch', 'AbortError')
  }
}
