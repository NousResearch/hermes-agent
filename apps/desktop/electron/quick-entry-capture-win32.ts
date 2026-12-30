import { desktopCapturer, WebContentsView } from 'electron'

// Runs in a detached sandbox. Keep this function self-contained: no strings
// from the window list or the Quick Entry renderer enter the script.
async function readFrame() {
  const video = document.createElement('video')
  // Chromium otherwise downscales wide or tall windows before we can read the frame.
  const maxEdge = 4096
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: { width: { max: maxEdge }, height: { max: maxEdge } },
    audio: false
  })
  let canvas: OffscreenCanvas

  try {
    video.muted = true
    video.srcObject = stream
    await video.play()
    const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight))
    canvas = new OffscreenCanvas(Math.ceil(video.videoWidth * scale), Math.ceil(video.videoHeight * scale))
    canvas.getContext('2d')!.drawImage(video, 0, 0, canvas.width, canvas.height)
  } finally {
    for (const track of stream.getTracks()) {
      track.stop()
    }
    video.srcObject = null
  }

  const png = await canvas.convertToBlob({ type: 'image/png' })

  return new Uint8Array(await png.arrayBuffer())
}

// The picker serializes captures. Only this disposable view uses this
// in-memory partition, so the app's renderers never gain display access.
export async function captureSelectedWindow(id: number, owner?: AbortSignal): Promise<Uint8Array | null> {
  const timeout = AbortSignal.timeout(5000)
  const signal = owner ? AbortSignal.any([owner, timeout]) : timeout
  const cancelled = Promise.withResolvers<null>()
  const cancel = () => cancelled.resolve(null)
  signal.throwIfAborted()
  signal.addEventListener('abort', cancel, { once: true })

  try {
    // Non-zero sizes ask Electron to render every window at the requested size.
    const lookup = desktopCapturer.getSources({
      types: ['window'],
      thumbnailSize: { width: 0, height: 0 },
      fetchWindowIcons: false
    })
    const sources = await Promise.race([cancelled.promise, lookup])
    const source = sources?.find(item => item.id.startsWith(`window:${id}:`))
    if (signal.aborted) {
      return null
    }

    if (!source) {
      throw new Error('the system does not offer this window for capture')
    }

    const view = new WebContentsView({
      webPreferences: {
        partition: 'quick-entry-capture',
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
        backgroundThrottling: false
      }
    })
    const contents = view.webContents
    const session = contents.session
    let granted = false

    try {
      // getDisplayMedia requires a secure origin. The blank document is
      // supplied locally and its CSP forbids loading any resources.
      const page = 'data:text/html,<meta http-equiv="Content-Security-Policy" content="default-src \'none\'">'
      const loading = contents.loadURL(page, { baseURLForDataURL: 'https://quick-entry.invalid/' })
      await Promise.race([cancelled.promise, loading])
      if (signal.aborted) {
        return null
      }

      session.setDisplayMediaRequestHandler((request, respond) => {
        const videoOnly = request.videoRequested && !request.audioRequested
        if (granted || signal.aborted || request.frame !== contents.mainFrame || !request.userGesture || !videoOnly) {
          respond(null)
          return
        }
        granted = true
        respond({ video: source })
      })

      const frame = contents.executeJavaScript(`(${readFrame.toString()})()`, true)
      const png = await Promise.race([cancelled.promise, frame])

      return granted && !signal.aborted ? png : null
    } finally {
      session.setDisplayMediaRequestHandler(null)
      // Keep the unattached view itself alive until the frame has been read.
      if (!view.webContents.isDestroyed()) {
        view.webContents.close()
      }
    }
  } finally {
    signal.removeEventListener('abort', cancel)
  }
}
