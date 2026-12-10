import { Codecs, persistentAtom } from '@/lib/persisted'

/** This device connects only when opened while another machine is Primary: the gateway keeper
 *  leaves its local gateway unstarted at launch. Off (the default) keeps it connected like every
 *  other machine. A Primary This device always connects, whatever this says. Every window shows
 *  the switch but one runs the keeper, so the atom follows the other windows. */
export const $localDeviceOnDemand = persistentAtom<boolean>(
  'hermes.desktop.localDeviceOnDemand.v1',
  false,
  Codecs.bool,
  { followOtherWindows: true }
)

export function setLocalDeviceOnDemand(onDemand: boolean): void {
  $localDeviceOnDemand.set(onDemand)
}
