import type { PortalGrantPermissions } from '../../../../electron/portal-grants-types'

/** The short access words: `Read`, `Read + Write`, `Full`, `Read + Watch`. */
export function accessLabel({ delete: remove, read, watch, write }: PortalGrantPermissions): string {
  const changes = [read && 'Read', write && 'Write', remove && 'Delete'].filter(Boolean)
  const level = changes.length === 3 ? 'Full' : changes.join(' + ')

  return watch ? `${level} + Watch` : level
}
