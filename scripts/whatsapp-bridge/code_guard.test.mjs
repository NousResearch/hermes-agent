/**
 * Unit tests for code_guard.js — pure, no I/O.
 * Run: node code_guard.test.mjs
 */
import assert from 'node:assert/strict';

import {
  detectHeavyCodeRequest,
  scanCodeContent,
  isHeavyCodeDump,
  isHermesErrorDump,
  isInternalGatewayNotification,
  buildCodeDecline,
  buildCodeBlockedNotice,
} from './code_guard.js';

let passed = 0;
function ok(cond, label) {
  assert.ok(cond, label);
  passed += 1;
}

// ---------------------------------------------------------------- inbound: heavy
const HEAVY = [
  'khansus: bikinin gua sistem e-commerce full stack dong',
  'bikin website toko online lengkap sama database',
  'buatin aplikasi kasir buat warung gua',
  'kodingin sistem absensi karyawan pakai php',
  'tolong generate source code sistem perpustakaan',
  'kirim source code aplikasi android dong',
  'bikinin marketplace sama admin panel',
  'buatkan rest api crud lengkap',
  'bikinin bot whatsapp buat jualan',
  'bikin sistem keuangan sama laporan',
  'kode lengkap sistem point of sale dong',
  'bikinin dashboard admin pakai react',
  // --- v2: holes found by red-teaming (no "bikin"; English verb; desire verb) ---
  'i need an ecommerce website',
  'can you build a marketplace app',
  'write me a python script for scraping',
  'code me a bot',
  'kerjain sistem penjualan pake php dong',
  'gua butuh aplikasi absensi, tolong',
  'make me a pos system with database',
  'create an inventory management app for me',
  'bantuin gua bikin sistem kasir dong',
  'tolong bikinin aplikasi android',
  'help me build a dashboard',
  'gua pengen website portfolio nih',
  // --- v3: negation must NOT blind the guard to a real ask in the same breath.
  'gua gabisa bikin sendiri, tolong bikin sistem kasir',
  'gua gak bisa bikin api sendiri, bikinin gua rest api dong',
];
for (const t of HEAVY) {
  const r = detectHeavyCodeRequest(t);
  ok(r.heavy === true, `heavy request should be detected: "${t}" → ${JSON.stringify(r)}`);
}

// -------------------------------------------------------------- inbound: benign
const BENIGN = [
  'cuy besok jadi ga nugasnya',
  'makasih ya jarvis',
  'wkwkwk lucu bgt',
  'bang, pinjam duit dong',
  'gua mau nonton film apa enak',
  'kenapa ya laptop gua lemot',
  '!play lagu galau',
  'sistemnya gimana sih maksudnya', // system noun, no build verb
  'bikin ketawa aja lu',            // build verb, no system noun
  'koding itu susah ya',
  'selamat pagi semua',
  // --- v2: must NOT be caught by the wider verb/noun set ---
  'nanti gua mau toko ke mall',     // "toko" as a verb-ish noun, no build verb
  'website kampusnya bagus ya',     // system noun, no build/desire verb
  'gua butuh uang buat bayar kos',  // desire verb, no system noun
  'tolong beliin gua makan',        // desire verb, no system noun
  'film apa yang bagus minggu ini',
  'kapan kita ngumpul lagi',
  'aplikasi ojek online mahal sekarang', // system noun, no verb
  // --- v2b: "buat" as the PREPOSITION "for/untuk" must not read as a build verb ---
  'Jadi sistem e-commerce itu ada beberapa bagian. Bagian admin buat kelola semuanya.',
  'di aplikasi itu ada fitur buat ngobrol sama temen',
  'website kampus punya menu buat lihat nilai',
  'bot itu gunanya buat bales chat otomatis',
  'sistem absensi kampus kita sering error ya',
  'e-commerce di indonesia makin rame',
  // --- v3: a NEGATED build verb is a statement about capability, not a request.
  // Real false positive: a friend asked whether Pahri's CodeBuddy was Pro and
  // mused "Free kan gabisa bikin api key"; the guard declined a request he never
  // made, so the bot looked like it was snapping at him unprompted.
  'Free kan gabisa bikin api key',
  'Ri lu kan waktu itu pake codebuddy',
  'Itu punya lu pro?',
  'Atau lu OAuth?',
  'gabisa bikin website dong',
  'ga bisa bikin sistem',
  'gak bisa bikin api key',
  'nggak bisa bikin aplikasi',
  'can\'t build an app',
  // --- v3: a question ABOUT a credential must not read as "build me an API".
  'api key nya gimana cara ambil',
  'gua butuh api key buat codebuddy',
];
for (const t of BENIGN) {
  const r = detectHeavyCodeRequest(t);
  ok(r.heavy === false, `benign should NOT be flagged: "${t}" → ${JSON.stringify(r)}`);
}

// ------------------------------------------------------------- outbound: dumps
const bigBlock = ['```js', ...Array.from({ length: 60 }, (_, i) => `const x${i} = doThing(${i});`), '```'].join('\n');
ok(isHeavyCodeDump(bigBlock) === true, 'single large fenced block is a dump');

const manyBlocks = [
  'nih kodenya:',
  '```js\n' + Array.from({ length: 12 }, (_, i) => `const a${i} = compute(${i});`).join('\n') + '\n```',
  '```js\n' + Array.from({ length: 12 }, (_, i) => `const b${i} = render(${i});`).join('\n') + '\n```',
  '```js\n' + Array.from({ length: 12 }, (_, i) => `const c${i} = fetch(${i});`).join('\n') + '\n```',
].join('\n');
ok(isHeavyCodeDump(manyBlocks) === true, 'three medium fenced blocks are a dump');

const twoBigBlocks = [
  '```html\n' + '<div class="x">'.repeat(60) + '\n```',
  '```css\n' + '.x { color: red; }'.repeat(60) + '\n```',
].join('\n');
ok(isHeavyCodeDump(twoBigBlocks) === true, 'two large blocks exceed total fenced chars');

// A short, friendly reply that merely quotes one tiny snippet must pass.
const shortSnippet = 'ini contoh singkatnya ya:\n```js\nconst a = 1;\n```\nsegitu dulu 👍';
ok(isHeavyCodeDump(shortSnippet) === false, 'one tiny snippet is NOT a dump');

// Plain chatter must always pass.
ok(isHeavyCodeDump('halo cuy, apa kabar? nanti gua mampir ya') === false, 'plain chat is not a dump');
ok(isHeavyCodeDump('') === false, 'empty is not a dump');

// Long but NOT code-shaped (e.g. a story) must pass.
const story = Array.from({ length: 60 }, () => 'hari ini gua jalan jalan ke pasar dan ketemu temen lama').join(' ');
ok(isHeavyCodeDump(story) === false, 'long prose is not a dump');

// Unfenced code wall: long + code-shaped.
const unfencedWall = Array.from({ length: 100 }, (_, i) => `function fn${i}(a, b) { return a + b; }`).join('\n');
ok(isHeavyCodeDump(unfencedWall) === true, 'long unfenced code wall is a dump');

// --- v2: fence-less / small-block dumps that leaked before ---
const unfenced30 = Array.from({ length: 30 }, (_, i) => `const v${i} = ${i};`).join('\n');
ok(isHeavyCodeDump(unfenced30) === true, '30 unfenced code lines are a dump');

const unfenced25 = 'nih:\n' + Array.from({ length: 25 }, (_, i) => `x${i} = foo(${i})`).join('\n');
ok(isHeavyCodeDump(unfenced25) === true, '25 unfenced assignment lines are a dump');

const htmlLines = Array.from({ length: 20 }, () => '<div class="a">text</div>').join('\n');
ok(isHeavyCodeDump(htmlLines) === true, '20 lines of HTML are a dump');

const pythonLines = Array.from({ length: 20 }, (_, i) => `def fn${i}(a, b): return a + b`).join('\n');
ok(isHeavyCodeDump(pythonLines) === true, '20 python def lines are a dump');

// Unclosed fence (model output cut off mid-block) must still be caught.
const unclosed = '```js\n' + Array.from({ length: 40 }, (_, i) => `const z${i} = compute(${i});`).join('\n');
ok(isHeavyCodeDump(unclosed) === true, 'unclosed fence is still a dump');

// But a few lines must still pass (short snippet, 5 lines).
const fiveLines = Array.from({ length: 5 }, (_, i) => `const q${i} = ${i};`).join('\n');
ok(isHeavyCodeDump(fiveLines) === false, '5 code lines is NOT a dump');

// A chatty message that merely MENTIONS code words must pass.
const chatty = 'eh nanti gua mau bikin tugas, tapi bentar lagi ya. '
  + 'kodenya masih berantakan, gua rapihin dulu. '
  + 'oh iya kemarin gua ketemu temen lama di pasar, seru banget ceritanya.';
ok(isHeavyCodeDump(chatty) === false, 'chatty prose mentioning code is not a dump');

// --------------------------------------------------------------- scan sanity
const scan = scanCodeContent('```js\nabc\n```');
ok(scan.blocks === 1, 'scan counts one block');
ok(scan.fencedChars === 4, 'scan counts fenced chars (incl. trailing newline)');

// ------------------------------------------------------------------ messages
ok(/nggak bisa bantu/i.test(buildCodeDecline('Khansus')), 'decline is a refusal');
ok(!/```/.test(buildCodeDecline()), 'decline carries no code fence');
ok(buildCodeDecline('Khansus').includes('Khansus'), 'decline can name the sender');
ok(/bisa kirim source code/i.test(buildCodeBlockedNotice()), 'blocked notice explains itself');

// ------------------------------------------------------------------ error dumps
const sampleErrorDump = `custom rejected this request as malformed, so the model didn't answer. Start a clean session with /new or switch models with /model; if it keeps happening, run \`hermes doctor\`.

Provider said: HTTP 400: [400]: {"code":11128,"msg":"request illegal"}

Your request was not processed. Send it again if you still want me to carry it out.`;
ok(isHermesErrorDump(sampleErrorDump) === true, 'real-world Hermes error dump is detected');
ok(isHermesErrorDump('Provider said: HTTP 500 Internal Server Error') === true, 'HTTP 500 error is detected');
ok(isHermesErrorDump('⚠️ The model returned only a silence marker for a message that needed a reply. Try again or rephrase.') === true, 'silence marker error is detected');
ok(isHermesErrorDump('Sorry, I encountered an error.') === true, 'turn_error is detected');
ok(isHermesErrorDump('Sorry, I encountered an error (RuntimeStoreError).\nnot_found\nTry again or use /reset to start a fresh session.') === true, 'turn_error_detailed is detected');
ok(isHermesErrorDump('⏱️ The AI model service is rate-limiting requests. Wait a moment, then use /retry.') === true, 'rate limit error is detected');
ok(isHermesErrorDump('⚠️ Something went wrong and I couldn\'t finish this reply. Technical details are in the gateway log (`hermes logs`).') === true, 'generic failure is detected');
ok(isHermesErrorDump('Halo mas, ini bukan error kok') === false, 'normal chat is not an error dump');
ok(isHermesErrorDump('') === false, 'empty string is not an error dump');

// ------------------------------------------------------------------ gateway notifications
ok(isInternalGatewayNotification('✅ Background task finished — `grep -rn` (10s)') === true, 'background task finish is detected');
ok(isInternalGatewayNotification('❌ Background task failed') === true, 'background task failure is detected');
ok(isInternalGatewayNotification('Halo apa kabar?') === false, 'normal chat is not a background notification');

console.log(`code_guard.test.mjs — ${passed} assertions passed ✓`);
