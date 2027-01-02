import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';

import { callerGone, createSendQueue } from './send_queue.js';

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// The queue on one connected socket; `resets` lists the sockets it asked to replace.
function queueOn(sock, overrides = {}) {
  const resets = [];
  const queue = createSendQueue({
    getSocket: () => sock,
    isConnected: () => true,
    resetSocket: async (socket) => { resets.push(socket); },
    defaultTimeoutMs: 1000,
    ...overrides,
  });
  return { ...queue, resets };
}

// A fake socket that records when each send starts and ends, and fails the test
// if two sends are ever in flight at once.
function recordingSocket(durations = {}, events = []) {
  let inFlight = 0;
  return {
    events,
    sendMessage(chatId, { label }) {
      inFlight += 1;
      assert.equal(inFlight, 1, `overlapping send on the socket: ${label}`);
      events.push(`start ${label}`);
      return delay(durations[label] ?? 0).then(() => {
        inFlight -= 1;
        events.push(`end ${label}`);
        return { key: { id: label } };
      });
    },
  };
}

test('a best-effort send that misses its deadline keeps the socket until it settles', async () => {
  const sock = recordingSocket({ reaction: 80 });
  const { sendWithTimeout, resets } = queueOn(sock);

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 20, ceilingMs: 500 });
  reaction.catch(() => sock.events.push('caller deadline'));
  const reply = sendWithTimeout('chat', { label: 'reply' });

  await assert.rejects(reaction, /timed out after 0.02s/);
  await reply;
  assert.deepEqual(sock.events, ['start reaction', 'caller deadline', 'end reaction', 'start reply', 'end reply']);
  assert.deepEqual(resets, []);
});

test('no send starts after its own deadline passed in the queue', async () => {
  const sock = recordingSocket({ slow: 80 });
  const { sendWithTimeout, resets } = queueOn(sock);

  const slow = sendWithTimeout('chat', { label: 'slow' });
  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 20, ceilingMs: 500 });
  const reply = sendWithTimeout('chat', { label: 'reply' }, {}, { timeoutMs: 30 });

  // The callers hear about it at their deadline, not when the queue gets to them.
  await Promise.all([assert.rejects(reaction, /timed out/), assert.rejects(reply, /timed out/)]);
  assert.deepEqual(sock.events, ['start slow']);
  await slow;
  await delay(10);
  assert.deepEqual(sock.events, ['start slow', 'end slow']);
  assert.deepEqual(resets, []);
});

test('a reaction stalled past its ceiling gets a new socket before the reply behind it starts', async () => {
  const events = [];
  const stalled = recordingSocket({ reaction: 120 }, events);
  const fresh = recordingSocket({}, events);
  let sock = stalled;
  const { sendWithTimeout, socketOpened } = queueOn(null, {
    getSocket: () => sock,
    resetSocket: async (socket) => {
      assert.equal(socket, stalled);
      events.push('reset');
      setTimeout(() => {
        sock = fresh;
        events.push('open');
        socketOpened();
      }, 30);
    },
  });

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 10, ceilingMs: 30 });
  const reply = sendWithTimeout('chat', { label: 'reply' });
  await assert.rejects(reaction, /timed out after 0.01s/);
  assert.equal((await reply).key.id, 'reply');
  assert.deepEqual(events, ['start reaction', 'reset', 'open', 'start reply', 'end reply']);

  // The stalled call settles late on the socket that was replaced; the queue keeps working.
  await delay(80);
  assert.equal(events.at(-1), 'end reaction');
  assert.equal((await sendWithTimeout('chat', { label: 'next' })).key.id, 'next');
});

test('a reply that expires while the socket is being replaced is not sent on the new one', async () => {
  const hung = { sendMessage: () => new Promise(() => {}) };
  const fresh = recordingSocket();
  let sock = hung;
  const { sendWithTimeout, socketOpened } = queueOn(null, { getSocket: () => sock });

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 10, ceilingMs: 20 });
  const reply = sendWithTimeout('chat', { label: 'reply' }, {}, { timeoutMs: 50 });
  await Promise.all([assert.rejects(reaction), assert.rejects(reply, /timed out after 0.05s/)]);

  sock = fresh;
  socketOpened();
  await sendWithTimeout('chat', { label: 'next' });
  assert.deepEqual(fresh.events, ['start next', 'end next']);
});

test('a failed socket reset frees the queue once the stalled call settles', async () => {
  const sock = recordingSocket({ reaction: 60 });
  const { sendWithTimeout } = queueOn(sock, { resetSocket: async () => { throw new Error('no reset'); } });

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 10, ceilingMs: 20 });
  const reply = sendWithTimeout('chat', { label: 'reply' });
  await assert.rejects(reaction);
  await reply;
  assert.deepEqual(sock.events, ['start reaction', 'end reaction', 'start reply', 'end reply']);
});

test('a reply waits for the replacement socket to open, not only to exist', async () => {
  const hung = { sendMessage: () => new Promise(() => {}) };
  const fresh = recordingSocket();
  let sock = hung;
  let connected = true;
  const { sendWithTimeout, socketOpened, resets } = queueOn(null, { getSocket: () => sock, isConnected: () => connected });

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 10, ceilingMs: 30 });
  const reply = sendWithTimeout('chat', { label: 'reply' });
  await assert.rejects(reaction);
  // The connection dropped by itself: bridge.js has the next socket, still connecting, at the ceiling.
  sock = fresh;
  connected = false;
  await delay(50);
  assert.deepEqual(fresh.events, []);

  connected = true;
  socketOpened();
  await reply;
  assert.deepEqual(fresh.events, ['start reply', 'end reply']);
  assert.deepEqual(resets, []);
});

test('a slow regular send frees the queue for replies, but no reaction joins or ends its socket', async () => {
  const started = [];
  let finishUpload;
  const sock = {
    sendMessage: (_chat, { label }) => {
      started.push(label);
      return label === 'upload' ? new Promise((resolve) => { finishUpload = resolve; }) : Promise.resolve({ key: { id: label } });
    },
  };
  const { sendWithTimeout, resets } = queueOn(sock);
  const react = (label) => sendWithTimeout('chat', { label }, {}, { timeoutMs: 20, ceilingMs: 30 });

  await assert.rejects(sendWithTimeout('chat', { label: 'upload' }, {}, { timeoutMs: 20 }), /timed out/);
  await assert.rejects(react('skipped'), /still being sent/);
  assert.equal((await sendWithTimeout('chat', { label: 'reply' })).key.id, 'reply');
  finishUpload();
  await delay(0);
  await react('reaction');
  assert.deepEqual(started, ['upload', 'reply', 'reaction']);
  assert.deepEqual(resets, []);
});

test('a reply whose HTTP caller hung up in the queue never starts, one that started is finished', async (t) => {
  const events = [];
  let finishSlow;
  const sock = {
    sendMessage: (_chat, { label }) => {
      events.push(`start ${label}`);
      if (label !== 'slow') return Promise.resolve();
      return new Promise((resolve) => {
        finishSlow = () => { events.push('end slow'); resolve(); };
      });
    },
  };
  const { sendWithTimeout } = queueOn(sock);
  const waiting = new Map(); // label -> resolvers for "the server queued it" and "it saw the hang-up"
  const server = http.createServer((req, res) => {
    const label = req.url.slice(1);
    const signal = callerGone(res);
    signal.addEventListener('abort', () => waiting.get(label).hungUp());
    sendWithTimeout('chat', { label }, {}, { signal }).then(() => res.end('sent'), () => res.end('failed'));
    waiting.get(label).queued();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const call = async (label) => {
    const abort = new AbortController();
    const hungUp = new Promise((resolve) => waiting.set(label, { hungUp: resolve }));
    const queued = new Promise((resolve) => { waiting.get(label).queued = resolve; });
    const answer = fetch(`http://127.0.0.1:${server.address().port}/${label}`, { signal: abort.signal })
      .then((res) => res.text(), () => 'no answer');
    await queued;
    return { answer, hangUp: () => { abort.abort(); return hungUp; } };
  };

  const slow = await call('slow');
  const gone = await call('gone');
  const kept = await call('kept');
  await slow.hangUp();
  await gone.hangUp();
  assert.deepEqual(events, ['start slow']);
  finishSlow();

  assert.equal(await kept.answer, 'sent');
  assert.deepEqual(events, ['start slow', 'end slow', 'start kept']);
});
