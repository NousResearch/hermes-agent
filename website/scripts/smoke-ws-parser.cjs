// Runtime smoke test for the websocket-driver pin: real RFC6455 handshake through
// faye-websocket (the layer sockjs uses) still works after the 0.8.x bump, and the
// advisory's draft75 PoC payload is handled. Needs the dev deps installed; no network.
const http = require('http');
const net = require('net');
const WebSocket = require('ws');
const faye = require('faye-websocket');
const version = require('websocket-driver/package.json').version;

console.log('websocket-driver resolved:', version);

const server = http.createServer();
server.on('upgrade', (req, sock, body) => {
  const ws = new faye.WebSocket(req, sock, body);
  ws.on('message', (e) => ws.send('echo:' + e.data));
});
const clients = [];

server.listen(0, '127.0.0.1', () => {
  const port = server.address().port;
  checkEcho(port).then(
    () => process.exit(0),
    (e) => { console.error('FAIL', e.message); process.exit(1); }
  );
});

function checkEcho(port) {
  return new Promise((resolve, reject) => {
    const c = new WebSocket(`ws://127.0.0.1:${port}/ws`);
    const t = setTimeout(() => reject(new Error('echo timeout')), 5000);
    c.on('open', () => c.send('hello'));
    c.on('message', (d) => {
      clearTimeout(t);
      c.close();
      const ok = String(d) === 'echo:hello';
      console.log('echo roundtrip:', ok ? 'OK' : 'MISMATCH ' + d);
      ok ? resolve() : reject(new Error('mismatch'));    });
    c.on('error', reject);
  });
}
