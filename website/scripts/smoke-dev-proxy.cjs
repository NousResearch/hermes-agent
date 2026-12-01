// Smoke test for the http-proxy-middleware pin: normal proxying still works, and an
// Upgrade request to a path outside pathFilter followed by a TCP RST does not crash
// (GHSA-hvp5-3mrg-q5hg, patched in 2.0.12). Needs the dev deps installed; no network.
const http = require('http');
const net = require('net');
const { createProxyMiddleware } = require('http-proxy-middleware');
const version = require('http-proxy-middleware/package.json').version;

console.log('http-proxy-middleware resolved:', version);

const target = http.createServer((req, res) => {
  res.writeHead(200, { 'content-type': 'text/plain' });
  res.end('upstream:' + req.url);
});
target.on('upgrade', (req, socket) => {
  socket.end(
    'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n'
  );
});

const front = http.createServer();

target.listen(0, '127.0.0.1', () => {
  let lastProps;
  front.on('upgrade', (req, socket, head) => {
    if (req.url.startsWith('/api')) lastProps.upgrade(req, socket, head);
    else socket.destroy();
  });
  front.on('request', (req, res) => {
    if (req.url.startsWith('/api')) lastProps(req, res);
    else res.end('frontend');
  });

  front.listen(0, '127.0.0.1', async () => {
    lastProps = createProxyMiddleware({
      target: 'http://127.0.0.1:' + target.address().port,
      pathFilter: '/api',
      ws: true,
      logLevel: 'silent',
    });
    const port = front.address().port;
    let failed = false;
    const fail = (m) => { console.error('FAIL', m); failed = true; };

    // 1. normal HTTP proxy
    await new Promise((r) =>
      http.get(`http://127.0.0.1:${port}/api/x`, (res) => {
        let b = '';
        res.on('data', (d) => (b += d));
        res.on('end', () => {
          if (res.statusCode !== 200 || b !== 'upstream:/api/x') fail('proxy body=' + b);
          else console.log('http proxy passthrough: OK');
          r();
        });
      }).on('error', (e) => { fail('http ' + e.message); r(); })
    );

    // 2. Upgrade request outside pathFilter, then hard RST
    await new Promise((r) => {
      const s = net.connect(port, '127.0.0.1', () => {
        s.write('GET /not-api HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n');
        setTimeout(() => {
          s.resetAndDestroy ? s.resetAndDestroy() : s.destroy();
          r();
        }, 150);
      });
      s.on('error', (e) => { fail('rst socket ' + e.message); r(); });
    });
    await new Promise((r) => setTimeout(r, 400));
    console.log('upgrade-outside-filter + RST: front server still listening =', front.listening);

    // 3. proxy must still serve after the RST
    await new Promise((r) =>
      http.get(`http://127.0.0.1:${port}/api/after`, (res) => {
        let b = '';
        res.on('data', (d) => (b += d));
        res.on('end', () => {
          if (b !== 'upstream:/api/after') fail('post-rst body=' + b);
          else console.log('proxy alive after RST: OK');
          r();
        });
      }).on('error', (e) => { fail('post-rst ' + e.message); r(); })
    );

    console.log(failed ? 'RESULT: FAILED' : 'RESULT: OK');
    process.exit(failed ? 1 : 0);
  });
});
