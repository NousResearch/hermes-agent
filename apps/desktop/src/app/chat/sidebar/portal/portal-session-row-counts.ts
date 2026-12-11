import type { PortalDensity } from '@/store/portal-density'
import { isCondensedSidebarStyle, type PortalSidebarStyle } from '@/store/portal-sidebar-style'
import type { SessionInfo } from '@/types/hermes'

import type { SessionRowFormatters } from '../session-row-details'

/** The deterministic message/tool-call counts classic's comfortable row carries under its title
 *  (session-row-details.ts). They are baseline metadata, not one of the filter menu's Show toggles
 *  (`$sidebarRowMeta` has no count option), so only the room a row has decides them: the default
 *  cards look at comfortable spacing stacks the 20px title and the 16px caption inside the 36px
 *  row. Compact spacing and nested branch rows are shorter, and the Compact/Extra compact looks
 *  deliberately shed row content, so all of those get an empty string and keep the one-line row. */
export function portalSessionRowCounts(input: {
  branchRow: boolean
  density: PortalDensity
  formatters: SessionRowFormatters
  row: Pick<SessionInfo, 'message_count' | 'tool_call_count'>
  sidebarStyle: PortalSidebarStyle
}): string {
  if (input.branchRow || input.density === 'compact' || isCondensedSidebarStyle(input.sidebarStyle)) {
    return ''
  }

  return [
    input.row.message_count > 0 ? input.formatters.messageCount(input.row.message_count) : null,
    input.row.tool_call_count > 0 ? input.formatters.toolCallCount(input.row.tool_call_count) : null
  ]
    .filter(Boolean)
    .join(' · ')
}
