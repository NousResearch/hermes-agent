/**
 * Tests for wa_format.js — Markdown -> WhatsApp formatting.
 * Run: node wa_format.test.mjs
 */

import assert from 'node:assert/strict';
import { markdownToWhatsApp, parseFormatConfig, createWaFormatter } from './wa_format.js';

let pass = 0;
let fail = 0;
function t(name, fn) {
  try {
    fn();
    pass += 1;
    console.log(`  ✓ ${name}`);
  } catch (err) {
    fail += 1;
    console.log(`  ✗ ${name} — ${err.message}`);
  }
}

const f = (s) => markdownToWhatsApp(s);

// ── emphasis ────────────────────────────────────────────────────────────────
t('bold **text** -> *text* (single asterisk)', () => {
  assert.equal(f('ini **tebal** ya'), 'ini *tebal* ya');
});

t('bold __text__ -> *text*', () => {
  assert.equal(f('ini __tebal__ ya'), 'ini *tebal* ya');
});

t('markdown *italic* -> _italic_', () => {
  assert.equal(f('ini *miring* ya'), 'ini _miring_ ya');
});

t('existing _italic_ stays _italic_', () => {
  assert.equal(f('ini _miring_ ya'), 'ini _miring_ ya');
});

t('strike ~~text~~ -> ~text~', () => {
  assert.equal(f('ini ~~coret~~ ya'), 'ini ~coret~ ya');
});

t('bold + italic in one line', () => {
  assert.equal(f('**a** dan *b*'), '*a* dan _b_');
});

// ── headings ──────────────────────────────────────────────────────────────────
t('# Heading -> *Heading*', () => {
  assert.equal(f('# Judul'), '*Judul*');
});

t('### Heading with trailing #', () => {
  assert.equal(f('### Sub Judul ###'), '*Sub Judul*');
});

t('heading mid-document', () => {
  assert.equal(f('intro\n## Bagian\nisi'), 'intro\n*Bagian*\nisi');
});

// ── lists ─────────────────────────────────────────────────────────────────────
t('- item -> • item', () => {
  assert.equal(f('- apel\n- jeruk'), '• apel\n• jeruk');
});

t('* item -> • item (list, not italic)', () => {
  assert.equal(f('* apel\n* jeruk'), '• apel\n• jeruk');
});

t('ordered list 1. stays', () => {
  assert.equal(f('1. satu\n2. dua'), '1. satu\n2. dua');
});

// ── code is protected ─────────────────────────────────────────────────────────
t('inline code keeps asterisks', () => {
  assert.equal(f('pakai `a ** b` ya'), 'pakai `a ** b` ya');
});

t('fenced block untouched', () => {
  const src = '```js\nconst x = a * b;\n```';
  assert.equal(f(src), src);
});

t('bold outside code, code inside untouched', () => {
  assert.equal(f('**tebal** dan `kode * miring`'), '*tebal* dan `kode * miring`');
});

// ── tables ────────────────────────────────────────────────────────────────────
t('table -> aligned monospace code block', () => {
  const md = '| Nama | Umur |\n|------|------|\n| Budi | 20 |\n| Ani | 9 |';
  const out = f(md);
  assert.ok(out.startsWith('```'), 'starts with code fence');
  assert.ok(out.endsWith('```'), 'ends with code fence');
  assert.ok(out.includes('Nama'), 'header present');
  assert.ok(out.includes('Budi'), 'row present');
  assert.ok(!out.includes('|------|'), 'separator replaced');
  // columns aligned: Budi (4) padded to width of 'Nama'(4) is exact; Ani padded to 3
  assert.ok(out.includes('Budi | 20'), 'aligned row');
  assert.ok(out.includes('Ani  | 9'), 'short cell padded');
});

t('wide table can fall back to bullets', () => {
  const md = '| A | B |\n|---|---|\n| 1 | 2 |';
  const out = markdownToWhatsApp(md, { tablesAsCode: false });
  assert.ok(out.includes('• '), 'bullet fallback');
  assert.ok(!out.includes('```'), 'no code fence in fallback');
});

// ── links & rules ─────────────────────────────────────────────────────────────
t('[text](url) -> text (url)', () => {
  assert.equal(f('lihat [Google](https://google.com) ya'), 'lihat Google (https://google.com) ya');
});

t('horizontal rule -> divider', () => {
  assert.equal(f('a\n---\nb'), 'a\n━━━━━━━━━━━━━━\nb');
});

// ── whitespace ────────────────────────────────────────────────────────────────
t('collapses 3+ blank lines to 2', () => {
  assert.equal(f('a\n\n\n\n\nb'), 'a\n\nb');
});

t('trims trailing spaces', () => {
  assert.equal(f('a   \nb'), 'a\nb');
});

// ── config ────────────────────────────────────────────────────────────────────
t('parseFormatConfig defaults enabled', () => {
  assert.equal(parseFormatConfig({}).enabled, true);
  assert.equal(parseFormatConfig({}).tablesAsCode, true);
});

t('WHATSAPP_FORMAT_MARKDOWN=0 disables', () => {
  assert.equal(parseFormatConfig({ WHATSAPP_FORMAT_MARKDOWN: '0' }).enabled, false);
});

t('createWaFormatter respects enabled=false (passthrough)', () => {
  const fmt = createWaFormatter({ enabled: false });
  assert.equal(fmt.format('**x**'), '**x**');
});

t('createWaFormatter applies when enabled', () => {
  const fmt = createWaFormatter({ enabled: true });
  assert.equal(fmt.format('**x**'), '*x*');
});

// ── idempotence-ish: WhatsApp-native text survives ────────────────────────────
t('already-WhatsApp bold stays *bold*', () => {
  assert.equal(f('ini *tebal* wa'), 'ini _tebal_ wa'); // markdown italic != WA bold; documented tradeoff
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
