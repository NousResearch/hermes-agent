// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'
import * as video from './voice-live-camera'

afterEach(() => {
  Reflect.deleteProperty(navigator, 'mediaDevices')
})

const click = { type: 'click', isTrusted: true }
function fixture() {
  const stop = vi.fn()
  const track = { stop, kind: 'video', readyState: 'live' }
  const capture = vi.fn(async () => ({ getTracks: () => [track] }))
  Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia: capture } })
  const replaceTrack = vi.fn(async (_track: unknown) => {})
  const tx = { currentDirection: 'sendonly', sender: { replaceTrack } }
  const addTransceiver = vi.fn(() => tx)
  const peer = { addTransceiver } as unknown as RTCPeerConnection
  return { peer, tx, replaceTrack, stop, track, capture, addTransceiver }
}

it('offers no video by default and only captures after a trusted click', async () => {
  const f = fixture()
  expect(video.reserveCamera(f.peer)).toBeNull()
  expect(f.addTransceiver).not.toHaveBeenCalled()
  const camera = video.reserveCamera(f.peer, true)!
  expect(f.addTransceiver).toHaveBeenCalledWith('video', { direction: 'sendonly' })
  await camera.click({ ...click, isTrusted: false })
  expect(f.capture).not.toHaveBeenCalled()
  await camera.click(click)
  expect(f.capture).toHaveBeenCalledWith({ audio: false, video: true })
  expect(f.replaceTrack).toHaveBeenCalledWith(f.track)
  camera.close()
  expect(f.stop).toHaveBeenCalledOnce()
  expect(f.replaceTrack).toHaveBeenLastCalledWith(null)
})

it('releases late grants without attaching after hangup', async () => {
  const f = fixture()
  const camera = video.reserveCamera(f.peer, true)!
  const pending = camera.click(click)
  camera.close()
  await pending
  await camera.click(click)
  expect(f.stop).toHaveBeenCalledOnce()
  expect(f.capture).toHaveBeenCalledOnce()
  expect(f.replaceTrack).not.toHaveBeenCalledWith(f.track)
})

it('leaves audio alone when the answer declines video', async () => {
  const f = fixture()
  f.tx.currentDirection = 'inactive'
  await video.reserveCamera(f.peer, true)!.click(click)
  expect(f.capture).not.toHaveBeenCalled()
})

it('shows sharing, stops on toggle, and recovers from a failed replacement', async () => {
  const f = fixture()
  const camera = video.reserveCamera(f.peer, true)!
  await camera.click(click)
  expect(camera.state.get()).toBe('sharing')
  await camera.click(click)
  expect(f.stop).toHaveBeenCalledOnce()
  expect(camera.state.get()).toBe('off')
  f.replaceTrack.mockRejectedValueOnce(new Error('unsupported'))
  await camera.click(click)
  expect(f.stop).toHaveBeenCalledTimes(2)
  expect(camera.state.get()).toBe('error')
})

it('cancels while the browser permission dialog is pending', async () => {
  const f = fixture()
  const camera = video.reserveCamera(f.peer, true)!
  const pending = camera.click(click)
  await camera.click(click)
  await pending
  expect(f.capture).toHaveBeenCalledOnce()
  expect(f.stop).toHaveBeenCalledOnce()
  expect(f.replaceTrack).not.toHaveBeenCalled()
})
