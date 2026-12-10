import { Codecs, persistentAtom } from '@/lib/persisted'

const KEY = 'hermes.desktop.localDeviceOnDemand.v1'

/** This device connects only when opened while another machine is Primary: the gateway keeper
 *  leaves its local gateway unstarted at launch. Off (the default) keeps it connected like every
 *  other machine. A Primary This device always connects, whatever this says. */
export const $localDeviceOnDemand = persistentAtom<boolean>(KEY, false, Codecs.bool)

// Every window shows the switch, but the gateway keeper runs in one: follow a change made in another.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === KEY) {
      $localDeviceOnDemand.set(event.newValue === 'true')
    }
  })
}

export function setLocalDeviceOnDemand(onDemand: boolean): void {
  $localDeviceOnDemand.set(onDemand)
}
