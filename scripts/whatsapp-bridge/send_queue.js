// Send queue: serialise sock.sendMessage() calls across concurrent HTTP
// handlers so sends do not overlap on a single Baileys socket, except that a
// regular send past its deadline stops holding back the next one. Overlapping
// sends are the root cause of cross-chat contamination (#33360): the WhatsApp
// protocol-level routing can misdeliver when two sendMessage() Promises race on
// the same socket. Each send also has a deadline (bridge.js explains the default).

function deadline(ms) {
  let timer;
  let expired = false;
  const promise = new Promise((_, reject) => {
    timer = setTimeout(() => {
      expired = true;
      reject(new Error(`sendMessage timed out after ${ms / 1000}s`));
    }, ms);
  });
  // It can pass before anything races it; an unhandled rejection would end the process.
  promise.catch(() => {});
  return { promise, expired: () => expired, clear: () => clearTimeout(timer) };
}

/**
 * Aborts when the HTTP caller hangs up before it got an answer. Call it before the
 * handler's first await, so a hang-up is not missed.
 */
export function callerGone(res) {
  const controller = new AbortController();
  res.on('close', () => {
    if (!res.writableEnded) controller.abort();
  });
  return controller.signal;
}

/**
 * `resetSocket(socket)` ends a stalled socket so the bridge reconnects; the bridge
 * calls the returned `socketOpened()` whenever a socket is open again.
 */
export function createSendQueue({ getSocket, isConnected, resetSocket, defaultTimeoutMs }) {
  let tail = Promise.resolve();
  let openWaiters = [];
  const unsettled = new WeakMap(); // socket -> regular sends still running on it, also past their deadline

  function socketOpened() {
    const waiters = openWaiters;
    openWaiters = [];
    for (const resolve of waiters) resolve();
  }

  // The stalled call may still write to its socket, so nothing else may use that one: end it
  // and wait for its replacement.
  async function replaceSocket(stalled, settled) {
    const replaced = getSocket() !== stalled;
    if (replaced && isConnected()) return;
    const opened = new Promise((resolve) => openWaiters.push(resolve));
    if (replaced) { // a reconnect is under way
      await opened;
      return;
    }
    try {
      await resetSocket(stalled);
    } catch {
      // The socket may have survived, so no replacement is certain; its own call ending also frees it.
      await Promise.race([settled, opened]);
      return;
    }
    await opened;
  }

  function countSend(socket, change) {
    unsettled.set(socket, (unsettled.get(socket) ?? 0) + change);
  }

  async function sendRegular(send, callerDeadline) {
    const socket = getSocket();
    const call = send(socket);
    countSend(socket, 1);
    const settle = () => countSend(socket, -1);
    call.then(settle, settle);
    return Promise.race([call, callerDeadline.promise]);
  }

  async function sendWithCeiling(send, ceilingMs) {
    const socket = getSocket();
    // Only a send past its deadline can still run here. It may be a slow upload, so a best-effort
    // send must neither share its socket nor end it.
    if (unsettled.get(socket)) throw new Error('An earlier message is still being sent');
    const ceiling = deadline(ceilingMs);
    const call = send(socket);
    try {
      return await Promise.race([call, ceiling.promise]);
    } catch (err) {
      if (ceiling.expired()) await replaceSocket(socket, call.catch(() => {}));
      throw err;
    } finally {
      ceiling.clear();
    }
  }

  /**
   * Queue one send. A send that is still waiting when `timeoutMs` passes or `signal` aborts
   * never starts: its caller has reported a failure and may have sent something else since.
   *
   * `ceilingMs` is for best-effort sends (reactions), which must not use up the time of the
   * reply behind them: the caller gets its short deadline, the call keeps the queue until it
   * settles, and at the ceiling the socket is replaced. Other sends free the queue at their own
   * deadline without a reset, which would cut off a large upload that is only slow.
   */
  function sendWithTimeout(chatId, payload, options = {}, { timeoutMs = defaultTimeoutMs, ceilingMs, signal } = {}) {
    const caller = deadline(timeoutMs);
    const send = (socket) => socket.sendMessage(chatId, payload, options);
    const queued = tail.then(() => {
      if (caller.expired()) return caller.promise;
      if (signal?.aborted) throw new Error('The caller gave up before this message was sent');
      return ceilingMs ? sendWithCeiling(send, ceilingMs) : sendRegular(send, caller);
    });
    tail = queued.catch(() => {});
    return Promise.race([queued, caller.promise]).finally(caller.clear);
  }

  return { sendWithTimeout, socketOpened };
}
