import { useStore } from '@nanostores/react'

import { $callCamera, type reserveCamera } from '@/lib/voice-live-camera'

const labels = {
  error: 'Camera unavailable · Retry sharing with GPT-Live',
  off: 'Share camera with GPT-Live',
  opening: 'Starting camera · Cancel',
  sharing: 'Sharing camera with GPT-Live · Stop',
  unavailable: 'Camera unsupported · Audio only'
}

function CameraButton({ camera }: { camera: NonNullable<ReturnType<typeof reserveCamera>> }) {
  const state = useStore(camera.state)
  const sharing = state === 'sharing'
  return (
    <button
      aria-live="polite"
      aria-pressed={sharing}
      className={`fixed right-4 top-14 z-[1000] rounded-full px-4 py-2 text-sm text-white shadow-lg ${sharing ? 'bg-red-700' : 'bg-neutral-800'}`}
      disabled={state === 'unavailable'}
      onClick={event => void camera.click(event.nativeEvent)}
      type="button"
    >
      {labels[state]}
    </button>
  )
}

/** Keep the stop control visible even when the caller navigates away from chat. */
export function LiveCameraControl() {
  const camera = useStore($callCamera)
  return camera ? <CameraButton camera={camera} /> : null
}
