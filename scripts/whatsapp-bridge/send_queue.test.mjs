import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';

import { callerGone, createSendQueue } from './send_queue.js';

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const unused = () => assert.fail('no socket reset expected');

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
  const { sendWithTimeout } = createSendQueue({ getSocket: () => sock, resetSocket: unused, defaultTimeoutMs: 1000 });

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 20, ceilingMs: 500 });
  reaction.catch(() => sock.events.push('caller deadline'));
  const reply = sendWithTimeout('chat', { label: 'reply' });

  await assert.rejects(reaction, /timed out after 0.02s/);
  await reply;
  assert.deepEqual(sock.events, ['start reaction', 'caller deadline', 'end reaction', 'start reply', 'end reply']);
});

test('no send starts after its own deadline passed in the queue', async () => {
  const sock = recordingSocket({ slow: 80 });
  const { sendWithTimeout } = createSendQueue({ getSocket: () => sock, resetSocket: unused, defaultTimeoutMs: 1000 });

  const slow = sendWithTimeout('chat', { label: 'slow' });
  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 20, ceilingMs: 500 });
  const reply = sendWithTimeout('chat', { label: 'reply' }, {}, { timeoutMs: 30 });

  // The callers hear about it at their deadline, not when the queue gets to them.
  await Promise.all([assert.rejects(reaction, /timed out/), assert.rejects(reply, /timed out/)]);
  assert.deepEqual(sock.events, ['start slow']);
  await slow;
  await delay(10);
  assert.deepEqual(sock.events, ['start slow', 'end slow']);
});

test('a reaction stalled past its ceiling gets a new socket before the reply behind it starts', async () => {
  const events = [];
  const stalled = recordingSocket({ reaction: 120 }, events);
  const fresh = recordingSocket({}, events);
  let sock = stalled;
  const { sendWithTimeout, socketOpened } = createSendQueue({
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
    defaultTimeoutMs: 1000,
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
  const { sendWithTimeout, socketOpened } = createSendQueue({
    getSocket: () => sock, resetSocket: async () => {}, defaultTimeoutMs: 1000,
  });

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
  const { sendWithTimeout } = createSendQueue({
    getSocket: () => sock, resetSocket: async () => { throw new Error('no reset'); }, defaultTimeoutMs: 1000,
  });

  const reaction = sendWithTimeout('chat', { label: 'reaction' }, {}, { timeoutMs: 10, ceilingMs: 20 });
  const reply = sendWithTimeout('chat', { label: 'reply' });
  await assert.rejects(reaction);
  await reply;
  assert.deepEqual(sock.events, ['start reaction', 'end reaction', 'start reply', 'end reply']);
});

test('a slow regular send frees the queue at its deadline and keeps its socket', async () => {
  const started = [];
  const sock = {
    sendMessage: (_chat, { label }) => {
      started.push(label);
      return label === 'upload' ? new Promise(() => {}) : Promise.resolve({ key: { id: label } });
    },
  };
  const { sendWithTimeout } = createSendQueue({ getSocket: () => sock, resetSocket: unused, defaultTimeoutMs: 1000 });

  await assert.rejects(sendWithTimeout('chat', { label: 'upload' }, {}, { timeoutMs: 20 }), /timed out/);
  assert.equal((await sendWithTimeout('chat', { label: 'reply' })).key.id, 'reply');
  assert.deepEqual(started, ['upload', 'reply']);
});

test('a reply whose HTTP caller hung up in the queue never starts, one that started is finished', async (t) => {
  const sock = recordingSocket({ slow: 80 });
  const { sendWithTimeout } = createSendQueue({ getSocket: () => sock, resetSocket: unused, defaultTimeoutMs: 1000 });
  const server = http.createServer((req, res) => {
    sendWithTimeout('chat', { label: req.url.slice(1) }, {}, { signal: callerGone(res) })
      .then(() => res.end('sent'), () => res.end('failed'));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const call = (label, timeoutMs) => fetch(`http://127.0.0.1:${server.address().port}/${label}`, {
    signal: AbortSignal.timeout(timeoutMs),
  }).then((res) => res.text());

  const slow = call('slow', 40);
  while (!sock.events.length) await delay(1);
  const gone = call('gone', 20);
  const kept = call('kept', 1000);

  await Promise.all([assert.rejects(slow), assert.rejects(gone)]);
  assert.equal(await kept, 'sent');
  assert.deepEqual(sock.events, ['start slow', 'end slow', 'start kept', 'end kept']);
});
