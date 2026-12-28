/** Why a packaged self-update failed: the closed names `hermes.update.run` accepts as `failure_class`. */
export type UpdateFailureClass =
  | 'background_work_running'
  | 'canceled'
  | 'closed_before_install'
  | 'disk_full'
  | 'gateway_pause_failed'
  | 'install_not_applied'
  | 'lock_held'
  | 'permission_denied'
  | 'read_only_location'
  | 'store_refused'
  | 'unknown'

/** An update error whose message is for the user and whose class is all that telemetry may read. */
export class UpdateFailure extends Error {
  constructor(
    readonly failureClass: UpdateFailureClass,
    message: string
  ) {
    super(message)
    this.name = 'UpdateFailure'
  }
}

const FAILURE_CLASS_BY_ERRNO: Readonly<Record<string, UpdateFailureClass>> = {
  EACCES: 'permission_denied',
  ENOSPC: 'disk_full',
  EPERM: 'permission_denied'
}

/** Reads the error's class or errno, never its message. A rollback error keeps the original as its `cause`. */
export function updateFailureClass(error: unknown): UpdateFailureClass {
  let current: unknown = error

  for (let depth = 0; depth < 5 && current instanceof Error; depth += 1) {
    if (current instanceof UpdateFailure) {
      return current.failureClass
    }

    const code: unknown = (current as NodeJS.ErrnoException).code

    if (typeof code === 'string' && Object.hasOwn(FAILURE_CLASS_BY_ERRNO, code)) {
      return FAILURE_CLASS_BY_ERRNO[code]
    }

    current = current.cause
  }

  return 'unknown'
}
