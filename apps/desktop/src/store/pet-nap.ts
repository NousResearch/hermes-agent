import { computed } from 'nanostores'

import { $petActivity, $petAwakeState, $petInfo, onPetInteract, setPetActivity } from './pet'

/**
 * Opt-in nap: pets whose pet.json declares `behaviors.sleep` doze off after
 * `sleepAfterSeconds` idle. Leaving idle, a new delay, or the user touching the
 * pet wakes it and re-arms, so a sleeping pet never acts without waking first.
 * Returns a stop.
 */
export function startPetNap(): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined
  const $after = computed($petInfo, info => info.behaviors?.sleepAfterSeconds ?? 0)

  const arm = () => {
    clearTimeout(timer)

    if ($petActivity.get().sleepy) {
      setPetActivity({ sleepy: false })
    }

    if ($petAwakeState.get() === 'idle' && $after.get() > 0) {
      timer = setTimeout(() => setPetActivity({ sleepy: true }), $after.get() * 1000)
    }
  }

  arm()
  const offs = [$petAwakeState.listen(arm), $after.listen(arm), onPetInteract(arm)]

  return () => {
    clearTimeout(timer)
    offs.forEach(off => off())
  }
}
