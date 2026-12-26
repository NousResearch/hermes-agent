import { $connection } from './session'

/** Run `action` now, or once the window's first connection is published. */
export function whenConnected(action: () => void): void {
  if ($connection.get()) {
    action()

    return
  }

  const stop = $connection.listen(connection => {
    if (connection) {
      stop()
      // The boot hook moves the request scope to this connection right after publishing it.
      queueMicrotask(action)
    }
  })
}
