/**
 * Integration check: model Markdown -> waFormatter -> replyBanner, exactly as
 * formatOutgoingMessage composes it in bridge.js.
 */
import assert from 'node:assert/strict';
import { createWaFormatter, parseFormatConfig } from './wa_format.js';
import { createBannerFormatter, parseBannerConfig } from './reply_banner.js';

const waFormatter = createWaFormatter(parseFormatConfig({}));
const replyBanner = createBannerFormatter({
  ...parseBannerConfig({}),
  skip: () => false,
});

function pipeline(chatId, message) {
  const formatted = waFormatter.format(message);
  return replyBanner.decorate(chatId, formatted);
}

let pass = 0, fail = 0;
function t(name, fn) {
  try { fn(); pass++; console.log(`  ✓ ${name}`); }
  catch (e) { fail++; console.log(`  ✗ ${name} — ${e.message}`); }
}

t('bold model output becomes WhatsApp *bold*, banner header untouched', () => {
  const out = pipeline('c1', 'Ini **penting** banget');
  assert.ok(out.includes('Ini *penting* banget'), out);
  // Banner's own *Jarvis* must NOT be doubled or mangled.
  assert.ok(out.startsWith('🤖 *Jarvis*'), out);
  assert.ok(!out.includes('**Jarvis**'), out);
  assert.ok(!out.includes('*Jarvis**'), out);
});

t('markdown table becomes a monospace block, not raw pipes', () => {
  const md = '| Nama | Umur |\n| --- | --- |\n| Budi | 21 |\n| Ani | 20 |';
  const out = pipeline('c2', md);
  assert.ok(out.includes('```'), out);
  assert.ok(out.includes('Budi'), out);
  assert.ok(!out.includes('| --- |'), out);
});

t('heading becomes bold, list becomes bullets', () => {
  const out = pipeline('c3', '# Judul\n- satu\n- dua');
  assert.ok(out.includes('*Judul*'), out);
  assert.ok(out.includes('• satu'), out);
  assert.ok(!out.includes('# Judul'), out);
});

t('plain chat text passes through unchanged (minus banner)', () => {
  const body = 'Oke siap, gua cariin sekarang 😅';
  const out = pipeline('c4', body);
  assert.ok(out.includes(body), out);
});

t('banner footer present exactly once', () => {
  const out = pipeline('c5', 'halo');
  const count = (out.match(/pesan otomatis dari Jarvis/g) || []).length;
  assert.equal(count, 1, out);
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
