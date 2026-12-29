// First-token overhead witness for Node clients (the Ink TUI), loaded with NODE_OPTIONS=--require.
// Wraps the global WebSocket: stamps `tui.submit` when a prompt.submit frame is written and `tui.recv_delta`
// for the first message.delta frame read after it. Wall clock (Date.now()+fraction) into $FTO_WITNESS.
'use strict'
const fs = require('fs')
const out = process.env.FTO_WITNESS
const t0 = Date.now() - performance.now()
const emit = (ev, extra = {}) => {
  try {
    fs.appendFileSync(out, JSON.stringify({ ev, t: (t0 + performance.now()) / 1000, pid: process.pid, ...extra }) + '\n')
  } catch {}
}
let armed = false
const wrap = (Base) =>
  class FtoWebSocket extends Base {
    constructor(...args) {
      super(...args)
      this.addEventListener('message', (e) => {
        if (!armed) return
        const d = typeof e.data === 'string' ? e.data : ''
        if (d.includes('"message.delta"')) {
          armed = false
          emit('tui.recv_delta')
        }
      })
    }
    send(data) {
      if (typeof data === 'string' && data.includes('"prompt.submit"')) {
        armed = true
        let session = null
        try {
          session = JSON.parse(data).params.session_id || null
        } catch {}
        emit('tui.submit', { session })
      }
      return super.send(data)
    }
  }
if (out && typeof globalThis.WebSocket === 'function') {
  globalThis.WebSocket = wrap(globalThis.WebSocket)
}
