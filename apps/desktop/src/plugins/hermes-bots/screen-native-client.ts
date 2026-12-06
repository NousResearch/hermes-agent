import type { NativeScreenMessages } from './screen-native-locales'

/** Window-only Cua transport. Uses the same ticket, viewer identity and lease as noVNC. */
interface NativeWindow {
  kind?: string
  display_id?: string
  pid?: number
  window_id?: number
  app_name?: string
  title?: string
}
interface NativeFrame {
  type: string
  message?: string
  frame_id?: string
  data_url?: string
  unchanged?: boolean
  width?: number
  height?: number
  target?: NativeWindow
  windows?: NativeWindow[]
  cursor?: { x: number; y: number } | null
}
type Listener = (event: { detail?: { clean?: boolean; reason?: string } }) => void
type Command = Record<string, unknown>

export function nativeKey(
  event: Pick<KeyboardEvent, 'key' | 'ctrlKey' | 'altKey' | 'metaKey' | 'shiftKey'>
): Command | null {
  if (['Control', 'Alt', 'Meta', 'Shift', 'Dead'].includes(event.key)) return null
  if (event.key.length === 1 && !event.ctrlKey && !event.altKey && !event.metaKey) {
    return { type: 'text', text: event.key }
  }
  const names: Record<string, string> = {
    Enter: 'return',
    Escape: 'escape',
    Backspace: 'backspace',
    Delete: 'delete',
    ArrowLeft: 'left',
    ArrowRight: 'right',
    ArrowUp: 'up',
    ArrowDown: 'down',
    ' ': 'space'
  }
  const modifiers = [
    event.ctrlKey && 'ctrl',
    event.altKey && 'alt',
    event.metaKey && 'cmd',
    event.shiftKey && 'shift'
  ].filter(Boolean)
  return { type: 'key', key: [...modifiers, names[event.key] ?? event.key.toLowerCase()].join('+') }
}

export default class NativeWindowClient {
  scaleViewport = true
  resizeSession = false
  focusOnClick = true
  background = 'transparent'
  qualityLevel = 7
  private readonly root = document.createElement('div')
  private readonly canvas = document.createElement('canvas')
  private readonly picker = document.createElement('select')
  private readonly notice = document.createElement('div')
  private readonly listeners = new Map<string, Listener[]>()
  private readonly queue: Command[] = []
  private timer: ReturnType<typeof setTimeout> | undefined
  private deadline: ReturnType<typeof setTimeout> | undefined
  private pending = false
  private closed = false
  private connected = false
  private watching = true
  private refreshAfterReply = false
  private lastError = ''
  private frame = ''
  private target = ''
  private optionsKey = ''
  private desktop = false
  private sentAt = 0
  private image: HTMLImageElement | null = null
  private cursor: { x: number; y: number } | null = null
  private clickMark: { x: number; y: number; at: number } | null = null
  /** Latest viewer mouse position not yet sent; frame polls carry it so the Mac's pointer follows. */
  private hover: { x: number; y: number } | null = null

  constructor(
    host: HTMLElement,
    private readonly socket: WebSocket,
    private readonly text: NativeScreenMessages
  ) {
    this.root.style.cssText =
      'height:100%;display:flex;flex-direction:column;align-items:center;gap:8px;padding:8px;color:white'
    this.picker.style.cssText = 'max-width:90%;background:#252525;color:white;padding:6px;border-radius:5px'
    this.picker.setAttribute('aria-label', text.window)
    this.picker.disabled = true
    this.notice.style.cssText = 'font-size:12px;flex-shrink:0'
    // crosshair: the picture is a screenshot without the Mac's pointer, so always show where you aim
    this.canvas.style.cssText = 'max-width:100%;min-height:0;object-fit:contain;flex:1;outline:none;cursor:crosshair'
    this.canvas.tabIndex = 0
    this.canvas.setAttribute('aria-label', text.screen)
    this.root.append(this.picker, this.notice, this.canvas)
    host.append(this.root)
    this.picker.onchange = () => {
      const [pid, window_id] = this.picker.value.split(':').map(Number)
      this.queue.length = 0
      this.enqueue({ type: 'select', pid, window_id })
      this.focus()
    }
    this.canvas.onclick = event => {
      const point = this.pointer(event)
      if (point) {
        this.mark(point)
        this.enqueue({ type: 'click', ...point, double: event.detail === 2 })
      }
    }
    this.canvas.onmousemove = event => {
      if (!this.desktop || this.watching) return
      const point = this.pointer(event)
      if (point) this.hover = point
    }
    this.canvas.oncontextmenu = event => {
      event.preventDefault()
      const point = this.pointer(event)
      if (point) {
        this.mark(point)
        this.enqueue({ type: 'click', ...point, button: 'right' })
      }
    }
    this.canvas.onkeydown = event => {
      if (this.watching) return
      // Paste is delivered by the existing pane's paste listener, exactly once.
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'v') return
      event.preventDefault()
      event.stopPropagation()
      const command = nativeKey(event)
      if (command) this.enqueue(command)
    }
    this.canvas.addEventListener(
      'wheel',
      event => {
        event.preventDefault()
        this.enqueue({ type: 'scroll', direction: event.deltaY < 0 ? 'up' : 'down', ...(this.desktop ? this.pointer(event) : {}) })
      },
      { passive: false }
    )
    socket.addEventListener('open', () => this.send({ type: 'frame' }))
    socket.addEventListener('message', event => {
      void this.receive(String(event.data))
    })
    socket.addEventListener('close', event => {
      this.closed = true
      clearTimeout(this.timer)
      clearTimeout(this.deadline)
      this.emit('disconnect', { detail: { clean: event.wasClean, reason: event.reason } })
    })
  }

  get viewOnly() {
    return this.watching
  }
  set viewOnly(value: boolean) {
    const changed = this.watching !== value
    this.watching = value
    this.picker.disabled = value
    this.queue.length = 0
    if (changed) {
      this.frame = ''
      this.refreshAfterReply = this.pending
    }
    if (!value && this.socket.readyState === WebSocket.OPEN && !this.pending) this.send({ type: 'frame' })
  }
  addEventListener(name: string, listener: Listener) {
    this.listeners.set(name, [...(this.listeners.get(name) ?? []), listener])
  }
  private emit(name: string, event = {}) {
    for (const listener of this.listeners.get(name) ?? []) listener(event)
  }
  focus() {
    this.canvas.focus()
  }
  clipboardPasteFrom(text: string) {
    this.enqueue({ type: 'text', text })
  }
  disconnect() {
    this.closed = true
    clearTimeout(this.timer)
    clearTimeout(this.deadline)
    this.socket.close()
    this.root.remove()
  }
  private enqueue(command: Command) {
    if (this.watching || this.closed || this.queue.length >= 32) return
    this.lastError = ''
    const tail = this.queue.at(-1)
    if (command.type === 'scroll' && tail?.type === 'scroll' && tail.target === this.target && tail.direction === command.direction) {
      tail.amount = Math.min(30, Number(tail.amount ?? 3) + Number(command.amount ?? 3))
      if (command.x !== undefined) Object.assign(tail, { x: command.x, y: command.y })
    } else if (
      command.type === 'text' &&
      tail?.type === 'text' &&
      tail.target === this.target &&
      String(tail.text).length + String(command.text).length <= 16384
    ) {
      tail.text = String(tail.text) + String(command.text)
    } else {
      this.queue.push({ ...command, target: this.target })
    }
    if (!this.pending) this.next()
  }
  private send(command: Command) {
    if (this.closed || this.socket.readyState !== WebSocket.OPEN) return
    clearTimeout(this.timer)
    this.pending = true
    this.sentAt = performance.now()
    if (command.type === 'frame' && this.hover && this.desktop && !this.watching) {
      command = { ...command, hover: this.hover }
      this.hover = null
    }
    this.socket.send(JSON.stringify(command))
    this.deadline = setTimeout(() => {
      this.queue.length = 0
      this.socket.close(4001, 'Native capture timed out; reconnect')
    }, 30_000)
  }
  private next() {
    if (this.queue.length && !this.frame) {
      this.send({ type: 'frame' })
      return
    }
    const command = this.queue.shift()
    if (command && !this.watching && command.target === this.target) {
      this.send({ ...command, frame_id: this.frame })
    } else {
      const interval = document.hidden || this.root.getClientRects().length === 0 ? 1000 : 100
      this.timer = setTimeout(() => this.send({ type: 'frame' }), Math.max(16, interval - (performance.now() - this.sentAt)))
    }
  }
  private async draw(url?: string) {
    if (url) {
      const bitmap = new Image()
      bitmap.src = url
      await bitmap.decode()
      if (this.closed) return
      this.image = bitmap
    }
    this.paint()
  }
  private mark(point: { x: number; y: number }) {
    this.clickMark = { ...point, at: performance.now() }
    this.paint()
  }
  /** Screenshot, then the Mac's real pointer and a short ring where you last clicked. */
  private paint() {
    const bitmap = this.image
    const ctx = this.canvas.getContext('2d')
    if (!bitmap || !ctx) return
    if (this.canvas.width !== bitmap.naturalWidth) this.canvas.width = bitmap.naturalWidth
    if (this.canvas.height !== bitmap.naturalHeight) this.canvas.height = bitmap.naturalHeight
    ctx.drawImage(bitmap, 0, 0)
    const w = this.canvas.width, h = this.canvas.height
    const unit = Math.max(1, w / 1200)
    if (this.clickMark && performance.now() - this.clickMark.at < 1500) {
      ctx.beginPath()
      ctx.arc(this.clickMark.x * w, this.clickMark.y * h, 14 * unit, 0, Math.PI * 2)
      ctx.lineWidth = 3 * unit
      ctx.strokeStyle = 'rgba(255, 80, 80, 0.9)'
      ctx.stroke()
    }
    if (this.cursor) {
      const x = this.cursor.x * w, y = this.cursor.y * h, s = unit * 1.4
      ctx.beginPath()
      ctx.moveTo(x, y)
      ctx.lineTo(x, y + 17 * s)
      ctx.lineTo(x + 4.5 * s, y + 13 * s)
      ctx.lineTo(x + 8 * s, y + 20 * s)
      ctx.lineTo(x + 10.5 * s, y + 19 * s)
      ctx.lineTo(x + 7 * s, y + 12 * s)
      ctx.lineTo(x + 12.5 * s, y + 12 * s)
      ctx.closePath()
      ctx.fillStyle = 'black'
      ctx.fill()
      ctx.lineWidth = 1.5 * s
      ctx.strokeStyle = 'white'
      ctx.stroke()
    }
  }
  private pointer(event: MouseEvent) {
    const box = this.canvas.getBoundingClientRect()
    const scale = Math.min(box.width / this.canvas.width, box.height / this.canvas.height)
    const width = this.canvas.width * scale, height = this.canvas.height * scale
    const x = (event.clientX - box.left - (box.width - width) / 2) / width
    const y = (event.clientY - box.top - (box.height - height) / 2) / height
    return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y } : null
  }
  private updateNotice(message: NativeFrame) {
      if (message.type === 'error') this.lastError = message.message ?? ''
      if (message.target) this.desktop = message.target.kind === 'desktop'
      this.picker.hidden = this.desktop
      this.notice.textContent = this.lastError || message.message || (this.desktop ? this.text.desktop : this.watching ? '' : this.text.takeover)
  }
  private async receive(raw: string) {
    clearTimeout(this.deadline)
    try {
      const message = JSON.parse(raw) as NativeFrame
      this.updateNotice(message)
      const optionsKey = JSON.stringify(message.windows)
      if (message.windows && optionsKey !== this.optionsKey) {
        this.optionsKey = optionsKey
        const options = message.windows.map(window => {
          const option = document.createElement('option')
          option.value = `${window.pid}:${window.window_id}`
          option.textContent = `${window.app_name} — ${window.title ?? window.window_id}`
          return option
        })
        this.picker.replaceChildren(...options)
      }
      if (message.type === 'frame' && message.target && (message.data_url || message.unchanged)) {
        this.cursor = message.cursor ?? null
        await this.draw(message.data_url)
        if (this.closed) return
        this.frame = message.frame_id ?? ''
        this.target = this.desktop ? `desktop:${message.target.display_id}` : `${message.target.pid}:${message.target.window_id}`
        this.picker.value = this.target
      } else {
        this.frame = ''
        this.queue.length = 0
        if (message.type !== 'error') {
          this.image = null
          this.canvas.getContext('2d')?.clearRect(0, 0, this.canvas.width, this.canvas.height)
        }
      }
      if (!this.connected) {
        this.connected = true
        this.emit('connect')
      }
    } catch {
      this.notice.textContent = this.text.decodeError
      this.frame = ''
    }
    this.pending = false
    if (this.refreshAfterReply) {
      this.refreshAfterReply = false
      this.frame = ''
      this.send({ type: 'frame' })
      return
    }
    this.next()
  }
}
