import test from 'node:test';
import assert from 'node:assert/strict';
import net from 'node:net';
import { generateWAMessageContent } from '@whiskeysockets/baileys';
import { buildLinkPreview, carriesCode, firstLink, isPublicAddress, publicLookup, readCard, rememberLinks, withLinkPreview } from './link_preview.js';

test('only public addresses count as public', () => {
  for (const address of ['93.184.216.34', '100.63.255.255', '2606:2800:220:1:248:1893:25c8:1946']) assert.equal(isPublicAddress(address), true, address);
  for (const address of ['127.0.0.1', '10.1.2.3', '100.64.0.1', '169.254.169.254', '172.20.0.1', '192.168.1.1', '0.0.0.0', '::1', '::',
    'fd00::1', 'fe80::1', '::ffff:127.0.0.1', '64:ff9b::7f00:1', '2002:7f00:1::', 'localhost', '']) assert.equal(isPublicAddress(address), false, address);
});

test('a host with any private DNS answer is refused, in both callback shapes', () => {
  const answer = (...addresses) => (host, options, callback) => callback(null, addresses.map(address => ({ address, family: 4 })));
  const run = (all, resolve) => { let result; publicLookup('x.test', { all }, (...args) => { result = args; }, resolve); return result; };
  assert.match(run(false, answer('127.0.0.1'))[0].message, /not public/);
  assert.match(run(true, answer('93.184.216.34', '10.0.0.1'))[0].message, /not public/);
  assert.deepEqual(run(false, answer('93.184.216.34')), [null, '93.184.216.34', 4]);
  assert.deepEqual(run(true, answer('93.184.216.34')), [null, [{ address: '93.184.216.34', family: 4 }]]);
});

test('the first link is found without the sentence around it', () => {
  assert.equal(firstLink('See (https://example.com/a). And https://b.example'), 'https://example.com/a');
  assert.equal(firstLink('*https://example.com/x*'), 'https://example.com/x');
  assert.equal(firstLink('http://example.com only'), null);
  assert.equal(firstLink('nothing'), null);
});

test('links carrying a code are recognised, ordinary ones are not', () => {
  for (const link of ['https://x.example/r/Ab3dEf6hIj9kLmNoPqRsTuVwXyZ0123456789abcdEf', 'https://x.example/login?token=abc', 'https://x.example/#access_token=abc',
    'https://x.example/magic/3f2b8c1d9e4a5b6c7d8e9f00', 'https://x.example/reset/3f2b8c1d-9e4a-4b6c-8d8e-9f001122aabb', 'https://me:pw@x.example/']) assert.equal(carriesCode(link), true, link);
  for (const link of ['https://github.com/NousResearch/hermes-agent/pull/82547', 'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
    'https://example.com/news/2026-12-23-a-long-story-about-something-new']) assert.equal(carriesCode(link), false, link);
});

test('card text comes from the page tags, in any attribute order, decoded', () => {
  assert.deepEqual(readCard(`<title>Fallback</title><meta content='Tom &amp; Jerry&#39;s' property="og:title"><meta name=description content="A  b
 c"><meta property="og:image" content="/i.png?a=1&amp;b=2">`), { title: "Tom & Jerry's", description: 'A b c', image: '/i.png?a=1&b=2' });
  assert.equal(readCard('<title>Plain &#x1F600;</title>').title, 'Plain 😀');
  assert.equal(readCard('<title>Bad &#x110000;&#0;</title>').title, 'Bad');
});

test('private targets are never contacted, directly or by name', async t => {
  let connections = 0;
  const server = net.createServer(socket => { connections += 1; socket.destroy(); });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const { port } = server.address();
  assert.equal(await buildLinkPreview(`https://127.0.0.1:${port}/`), null);
  assert.equal(await buildLinkPreview(`https://localhost:${port}/`), null);
  assert.equal(connections, 0);
});

test('a page that never answers costs the card, not the message', async () => {
  const started = Date.now();
  assert.equal(await buildLinkPreview('https://slow.example/', { lookup: () => {}, deadlineMs: 50 }), null);
  assert.ok(Date.now() - started < 2000);
});

test('text always reaches Baileys with linkPreview set, so its own lookup never runs', async () => {
  const card = { 'matched-text': 'https://example.com', title: 'T', description: 'D' };
  assert.deepEqual(await withLinkPreview({ text: 'https://example.com', edit: 1 }, async () => card), { text: 'https://example.com', edit: 1, linkPreview: card });
  assert.equal((await withLinkPreview({ text: 'hi' })).linkPreview, null);
  const react = { react: { text: 'x' } };
  assert.equal(await withLinkPreview(react), react);

  let looked = 0;
  const options = { getUrlInfo: async () => { looked += 1; } };
  const plain = await generateWAMessageContent(await withLinkPreview({ text: 'https://example.com' }, async () => null), options);
  const carded = await generateWAMessageContent(await withLinkPreview({ text: 'https://example.com' }, async () => card), options);
  assert.equal(looked, 0);
  assert.equal(plain.extendedTextMessage.title ?? null, null);
  assert.equal(carded.extendedTextMessage.title, 'T');
});

test('one link is opened once while it is recent, and the list stays bounded', async () => {
  const opened = [];
  let time = 0;
  const card = rememberLinks(async link => { opened.push(link); return null; }, { keep: 2, forMs: 100, now: () => time });
  await card('a https://a.example');
  await card('a https://a.example and more');
  assert.deepEqual(opened, ['https://a.example']);
  time = 100;
  await card('https://a.example');
  await card('https://b.example');
  await card('https://c.example');
  await card('https://a.example');
  assert.equal(opened.length, 5);
});
