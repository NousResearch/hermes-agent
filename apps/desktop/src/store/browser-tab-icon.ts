/**
 * The favicon of the browser-hosted Desktop (Webapp): the avatar of the agent whose chat is on
 * screen, so tabs held open on different agents can be told apart.
 *
 * Like the chat's agent chip it needs a second agent to be worth saying, and like every avatar it
 * belongs to the redesign; otherwise the tab keeps the Hermes icon.
 */

import { computed } from 'nanostores'

import avatarSheet from '@/assets/agent-avatars-sheet.avif'
import { chatAgentCount } from '@/lib/chat-agent-identity'
import { hostHas } from '@/lib/host-capabilities'

import { setTabIcon } from './browser-tab-attention'
import { $browserTabAgent } from './browser-tab-title'
import { $fleetRoster } from './fleet-roster'
import {
  $portalAgentAvatars,
  $portalAgentPhotos,
  PORTAL_AVATAR_GRID,
  type ResolvedPortalAgentAvatar,
  resolvePortalAgentAvatar
} from './portal-agent-avatar'
import { $profileColors, $profiles } from './profile'
import { $portalShell } from './shell-variant'

const ICON_SIZE = 64
/** Same crop as `.portal-agent-orb-art`: hides the sheet's anti-bleed margin around each cell. */
const ART_ZOOM = 1.07

const $tabAvatar = computed(
  [
    $portalShell,
    $profiles,
    $fleetRoster,
    $browserTabAgent,
    $portalAgentAvatars,
    $profileColors,
    // Read inside `resolvePortalAgentAvatar`.
    $portalAgentPhotos
  ],
  (portal, profiles, roster, agent, avatars, colors) =>
    portal && chatAgentCount(profiles, roster) > 1
      ? resolvePortalAgentAvatar(agent.profile, avatars, colors, undefined, agent.connectionId)
      : null
)

/** `AgentOrb` (agent-orb.css) on a canvas. The tint is the mask's own hue, not its light-mode
 *  variant: the icon sits on the browser's tab strip, whatever theme the app wears. */
function drawAvatar(source: HTMLImageElement, avatar: ResolvedPortalAgentAvatar): null | string {
  const canvas = document.createElement('canvas')

  canvas.width = canvas.height = ICON_SIZE
  const context = canvas.getContext('2d')

  if (!context) {
    return null
  }
  const paint = (blend: GlobalCompositeOperation, color: string) => {
    context.globalCompositeOperation = blend
    context.fillStyle = color
    context.fillRect(0, 0, ICON_SIZE, ICON_SIZE)
  }

  const drawSquare = (centerX: number, centerY: number, edge: number) =>
    context.drawImage(source, centerX - edge / 2, centerY - edge / 2, edge, edge, 0, 0, ICON_SIZE, ICON_SIZE)

  context.arc(ICON_SIZE / 2, ICON_SIZE / 2, ICON_SIZE / 2, 0, Math.PI * 2)
  context.clip()
  paint('source-over', '#ffffff')

  if (avatar.image) {
    const { naturalHeight: height, naturalWidth: width } = source

    drawSquare(width / 2, height / 2, Math.min(width, height))
  } else {
    const cell = source.naturalWidth / PORTAL_AVATAR_GRID
    const column = avatar.index % PORTAL_AVATAR_GRID
    const row = Math.floor(avatar.index / PORTAL_AVATAR_GRID)

    drawSquare((column + 0.5) * cell, (row + 0.5) * cell, cell / ART_ZOOM)

    if (avatar.inverted) {
      // Inverts without `context.filter`, which Safari lacks.
      paint('difference', '#ffffff')
    }

    paint('lighten', avatar.mask.hue)
  }

  return canvas.toDataURL('image/png')
}

/** Keep the favicon on the focused agent. A no-op outside a browser host; returns the unsubscribe. */
export function installBrowserTabIcon(): () => void {
  if (!hostHas('tabTitleStatus')) {
    return () => {}
  }

  const hermesIcon = document.querySelector<HTMLLinkElement>('link[rel~="icon"]')?.href

  if (!hermesIcon) {
    return () => {}
  }

  let wanted: null | ResolvedPortalAgentAvatar = null

  const unsub = $tabAvatar.subscribe(avatar => {
    // The session list behind the focused agent changes far more often than its avatar does.
    if (
      avatar?.image === wanted?.image &&
      avatar?.index === wanted?.index &&
      avatar?.inverted === wanted?.inverted &&
      avatar?.mask === wanted?.mask
    ) {
      return
    }

    wanted = avatar

    if (!avatar) {
      setTabIcon(hermesIcon)

      return
    }

    const image = new Image()

    // Only the latest agent's artwork may land, however the loads finish.
    image.onload = () => {
      if (wanted !== avatar) {
        return
      }

      setTabIcon(drawAvatar(image, avatar) ?? hermesIcon)
    }
    image.onerror = () => wanted === avatar && setTabIcon(hermesIcon)
    image.src = avatar.image ?? avatarSheet
  })

  return () => {
    unsub()
    wanted = null
  }
}
