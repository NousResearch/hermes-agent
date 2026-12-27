/** Dropping a chat on a project in the redesigned sidebar. The session drag (session-drag.ts) asks
 *  this module what the pointer is over and hands it the release.
 *
 *  The pane zones a session drag targets stay put, so it measures them once. The sidebar does not:
 *  it scrolls under the held chat and live updates reflow it. A project is therefore looked up under
 *  the pointer, and a release files the chat only in the project that was marked when it happened. */
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { filePortalChat, portalChatFiling, type PortalChatRef } from '@/store/portal-chat-filing'
import { activePortalProjects } from '@/store/portal-projects'
import { $focusedStoredSessionId } from '@/store/session-focus'

import { DROP_HOVER_ATTR } from '../../drop-hover'

const PROJECT_DROP_SELECTOR = '[data-portal-project-drop]'

/** Marks a project group as a place to drop its own agent's chats. */
export const portalProjectDropProps = (ownerKey: string, projectId: string) => ({
  'data-portal-project-drop': projectId,
  'data-portal-project-owner': ownerKey
})

/** Whether a project inside `area` is among the elements under the pointer. */
export const isOverPortalProject = (under: Element[], area: HTMLElement) =>
  under.some(el => el.matches(PROJECT_DROP_SELECTOR) && area.contains(el))

// One press starts two drags: the session's, and the chat list's own (dnd-kit) reorder / pin / unpin.
// The session hears the release first, so a drop a project answered is claimed for the rest of that event.
let releaseClaimed = false

/** Whether a project already answered the release being handled. */
export const portalProjectTookDrop = () => releaseClaimed

export interface PortalProjectDrag {
  /** File the chat in the marked project if it still can go there. True when a project was marked:
   *  the release was for it, whether or not the chat moved. */
  drop: () => boolean
  end: () => void
  /** Mark the project under the pointer. True while there is one that takes this chat. */
  over: (x: number, y: number) => boolean
}

/** Start resolving project drops for a lifted chat; null when its agent has no other project. */
export function startPortalProjectDrag(chat: PortalChatRef, source: HTMLElement | null): null | PortalProjectDrag {
  const filing = portalChatFiling(chat)
  const ownerKey = agentSidebarKey(filing.owner)
  const targets = new Set(
    activePortalProjects(filing.entry.projects)
      .map(project => project.id)
      .filter(id => id !== filing.currentProjectId)
  )

  if (targets.size === 0) {
    return null
  }

  let marked: HTMLElement | null = null
  let point: { x: number; y: number } | null = null

  const projectAt = (x: number, y: number): HTMLElement | null => {
    // The lifted row travels with the pointer; whatever is directly beneath it is what the user sees
    // there, so a project covered by the Pinned shelf is not a target.
    const beneath = document.elementsFromPoint(x, y).find(el => !source?.contains(el) && !el.contains(source))
    const el = beneath?.closest<HTMLElement>(PROJECT_DROP_SELECTOR)

    return el?.dataset.portalProjectOwner === ownerKey && targets.has(el.dataset.portalProjectDrop ?? '') ? el : null
  }

  const mark = (el: HTMLElement | null) => {
    if (el !== marked) {
      marked?.removeAttribute(DROP_HOVER_ATTR)
      el?.setAttribute(DROP_HOVER_ATTR, 'true')
      marked = el
    }
  }

  // The list auto-scrolls under a pointer held still at its edge, which sends no pointer move.
  const onScroll = () => {
    if (point) {
      mark(projectAt(point.x, point.y))
    }
  }

  window.addEventListener('scroll', onScroll, { capture: true, passive: true })

  return {
    drop() {
      if (!marked || !point) {
        return false
      }

      releaseClaimed = true
      window.setTimeout(() => {
        releaseClaimed = false
      }, 0)

      // Read again: another device may have moved the chat, or changed the project, during the drag.
      const now = portalChatFiling(chat)
      const project = activePortalProjects(now.entry.projects).find(
        item => item.id === marked?.dataset.portalProjectDrop && item.id !== now.currentProjectId
      )

      if (project && projectAt(point.x, point.y) === marked) {
        // A folder opens only for the chat on screen, which would otherwise have no row in the sidebar.
        void filePortalChat(now, chat.sessionId, project, {
          reveal: $focusedStoredSessionId.get() === chat.sessionId
        })
      }

      return true
    },
    end() {
      window.removeEventListener('scroll', onScroll, { capture: true })
      mark(null)
    },
    over(x, y) {
      point = { x, y }
      mark(projectAt(x, y))

      return marked !== null
    }
  }
}
