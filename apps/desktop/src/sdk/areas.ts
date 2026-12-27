// Contribution-area constants the SDK barrel re-exports whole: host-owned
// areas with no feature module of their own, plus area contracts whose module
// lives in core but has no other public door.

export const PANES_AREA = 'panes'
export const STATUSBAR_AREAS = { left: 'statusBar.left', right: 'statusBar.right' } as const
/** Titlebar slots are PERMANENT mount points: a component registered here
 *  stays mounted across chat ↔ page navigation, so `useEffect` setup/cleanup
 *  runs once per registration, not once per route. Page-owned controls that
 *  should exist only while a page is up go to `WORKSPACE_PAGE_HEADER_AREA`. */
export const TITLEBAR_AREAS = { center: 'titleBar.center', left: 'titleBar.left', right: 'titleBar.right' } as const
/** The `composer.newChat` contract: an unsent chat's agent and project, and the way to change them. */
export type {
  ComposerNewChatAgent,
  ComposerNewChatContribution,
  ComposerNewChatProps
} from '@/app/chat/composer/contrib'
/** Which session a composer belongs to, read from inside a `composer.top` contribution: the
 *  main composer and every tile's answer for their own session, so a banner can tell whose
 *  chat it sits above. */
export { type ComposerSessionInfo, useComposerSession } from '@/app/chat/composer/scope'
export {
  SIDEBAR_SESSIONS_AREA,
  type SidebarAgent,
  type SidebarRowDetail,
  type SidebarSession,
  type SidebarSessionView
} from '@/app/chat/sidebar/session-view'
export {
  SIDEBAR_ARCHIVE_AREA,
  SIDEBAR_NEW_CHAT_AREA,
  type SidebarArchiveContribution,
  type SidebarNewChatContribution
} from '@/app/chat/sidebar/sidebar-actions'
/** Per-card labels on Kanban tiles: register a `KANBAN_CARD_AREAS.badges`
 *  data contribution whose `decorate({ id, status, tenant, assignee },
 *  { tenants })` returns `{ label, tone?, tooltip? }` (or a few, or `null`). Core paints
 *  them as text chips in the card's badge row, ordered by plugin id, capped
 *  per plugin, removed with the plugin. Never touch the board's markup.
 *  `KanbanCardBadges` is the row the board itself renders. */
export {
  KANBAN_CARD_AREAS,
  KANBAN_CARD_BADGE_HUES,
  KANBAN_CARD_BADGE_LIMITS,
  type KanbanCard,
  type KanbanCardBadge,
  type KanbanCardBadgeContribution,
  type KanbanCardBadgeHue,
  KanbanCardBadges,
  type KanbanCardBadgeTone,
  type KanbanCardBoard
} from '@/contrib/kanban-card-badges'
export {
  CHAT_OVERLAY_AREA,
  type ChatOverlay,
  type ChatOverlayActivity,
  type ChatTextEffect,
  useChatOverlay
} from '@/lib/chat-overlay'
/** Draw the `MEDIA:` files your package's OWN tools produced, in place of the
 *  built-in player (ownership is checked against the backend's tool registry). */
export {
  TOOL_MEDIA_RENDERER_AREA,
  type ToolMediaFile,
  type ToolMediaRendererContribution,
  type ToolMediaRendererProps
} from '@/lib/tool-media-renderers'
