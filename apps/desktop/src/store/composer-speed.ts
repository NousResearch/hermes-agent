import { composerOwnerPick } from './composer-owner-pick'

/** The speed picked for new chats: 'normal', 'priority' or 'ultrafast'; '' follows the profile's own tier,
 *  Ultrafast included. */
export const composerSpeed = composerOwnerPick('hermes.desktop.composer.speed-override.v1')
