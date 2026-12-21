// @vitest-environment jsdom
import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it, vi } from 'vitest'

import { $cameraOffers, reserveCamera } from '@/lib/voice-live-camera'

import { LiveCameraControl } from './live-camera-control'

it('shows the action only during a negotiated call and indicates sharing until disabled', async () => {
  const render = () => renderToStaticMarkup(<LiveCameraControl />)
  expect(render()).toBe('')
  const stop = vi.fn()
  const peer = { addTransceiver: () => ({ currentDirection: 'sendonly', sender: { replaceTrack: async () => {} } }) }
  const camera = reserveCamera(peer as unknown as RTCPeerConnection, true)!
  $cameraOffers.set(true)
  camera.publish()
  try {
    expect(render()).toContain('Share camera with GPT-Live')
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: {
      getUserMedia: async () => ({ getTracks: () => [{ kind: 'video', readyState: 'live', stop }] })
    } })
    await camera.click({ type: 'click', isTrusted: true })
    expect(render()).toContain('Sharing camera')
    $cameraOffers.set(false)
    expect(stop).toHaveBeenCalledOnce()
    expect(render()).toBe('')
  } finally {
    $cameraOffers.set(false)
    Reflect.deleteProperty(navigator, 'mediaDevices')
  }
})
