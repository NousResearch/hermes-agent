/**
 * Tests for reply_banner.js — the deterministic auto-reply frame.
 * Run: node reply_banner.test.mjs
 */

import assert from 'node:assert/strict';
import {
  DEFAULT_HEADER,
  DEFAULT_DIVIDER,
  DEFAULT_FOOTER,
  parseBannerConfig,
  createBannerFormatter,
  stripSelfBanner,
} from './reply_banner.js';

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

// ── parseBannerConfig ────────────────────────────────────────────────────────
t('defaults: enabled, standard frame, NO cooldown (frame every reply)', () => {
  const c = parseBannerConfig({});
  assert.equal(c.enabled, true);
  assert.equal(c.header, DEFAULT_HEADER);
  assert.equal(c.divider, DEFAULT_DIVIDER);
  assert.equal(c.footer, DEFAULT_FOOTER);
  assert.equal(c.cooldownMs, 0);
});

t('WHATSAPP_BANNER_ENABLED=0 turns the frame off', () => {
  assert.equal(parseBannerConfig({ WHATSAPP_BANNER_ENABLED: '0' }).enabled, false);
  assert.equal(parseBannerConfig({ WHATSAPP_BANNER_ENABLED: 'off' }).enabled, false);
  assert.equal(parseBannerConfig({ WHATSAPP_BANNER_ENABLED: 'false' }).enabled, false);
});

t('cooldown seconds are parsed and a garbage value falls back to 0', () => {
  assert.equal(parseBannerConfig({ WHATSAPP_BANNER_COOLDOWN_SECONDS: '60' }).cooldownMs, 60_000);
  assert.equal(parseBannerConfig({ WHATSAPP_BANNER_COOLDOWN_SECONDS: 'nope' }).cooldownMs, 0);
});

t('custom header / divider / footer come from env', () => {
  const c = parseBannerConfig({
    WHATSAPP_BANNER_HEADER: 'H',
    WHATSAPP_BANNER_DIVIDER: '=',
    WHATSAPP_BANNER_FOOTER: 'F',
  });
  assert.equal(c.header, 'H');
  assert.equal(c.divider, '=');
  assert.equal(c.footer, 'F');
});

// ── createBannerFormatter ────────────────────────────────────────────────────
let clock = 1_000_000;
const now = () => clock;

t('every message to a chat gets header, divider and footer (no cooldown)', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now });
  const out = f.decorate('62811@s.whatsapp.net', 'halo');
  assert.equal(out, `${DEFAULT_HEADER}\n${DEFAULT_DIVIDER}\nhalo\n\n${DEFAULT_FOOTER}`);
  clock += 1;
  const second = f.decorate('62811@s.whatsapp.net', 'lagi');
  assert.equal(second, `${DEFAULT_HEADER}\n${DEFAULT_DIVIDER}\nlagi\n\n${DEFAULT_FOOTER}`);
});

t('an explicit cooldown still suppresses the repeat inside the window', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now, cooldownMs: 60_000 });
  f.decorate('62811@s.whatsapp.net', 'satu');
  clock += 30_000;
  assert.equal(f.decorate('62811@s.whatsapp.net', 'dua'), 'dua');
});

t('after an explicit cooldown the frame is stamped again', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now, cooldownMs: 60_000 });
  f.decorate('62811@s.whatsapp.net', 'satu');
  clock += 60_000;
  assert.ok(f.decorate('62811@s.whatsapp.net', 'dua').startsWith(DEFAULT_HEADER));
});

t('an already-framed message is returned untouched (edit idempotence)', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now });
  const once = f.decorate('a@s.whatsapp.net', 'halo');
  assert.equal(f.decorate('a@s.whatsapp.net', once), once);
});

t('disabled formatter is a pass-through', () => {
  const f = createBannerFormatter({ enabled: false, now });
  assert.equal(f.decorate('a@s.whatsapp.net', 'halo'), 'halo');
});

t('empty / nullish messages are passed through', () => {
  const f = createBannerFormatter({ now });
  assert.equal(f.decorate('a@s.whatsapp.net', ''), '');
  assert.equal(f.decorate('a@s.whatsapp.net', null), '');
  assert.equal(f.decorate('a@s.whatsapp.net', undefined), '');
});

t('whitespace-only messages are passed through unframed', () => {
  const f = createBannerFormatter({ now });
  assert.equal(f.decorate('a@s.whatsapp.net', '   \n  '), '   \n  ');
});

t('skip() excludes the owner chat', () => {
  const f = createBannerFormatter({ now, skip: (id) => id === 'owner@s.whatsapp.net' });
  assert.equal(f.decorate('owner@s.whatsapp.net', 'halo'), 'halo');
  assert.ok(f.decorate('friend@s.whatsapp.net', 'halo').startsWith(DEFAULT_HEADER));
});

t('custom header / divider / footer are honoured', () => {
  const f = createBannerFormatter({ now, header: 'H', divider: '=', footer: 'F' });
  assert.equal(f.decorate('x@s.whatsapp.net', 'body'), 'H\n=\nbody\n\nF');
});

t('an empty divider and footer collapse to just header + body', () => {
  const f = createBannerFormatter({ now, divider: '', footer: '' });
  assert.equal(f.decorate('y@s.whatsapp.net', 'body'), `${DEFAULT_HEADER}\nbody`);
});

t('options.footer overrides default footer on per-message basis', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now });
  const customFooter = '> _pesan otomatis dari Jarvis · reply pesan ini atau sebut "jarvis"_';
  const out = f.decorate('62811@s.whatsapp.net', 'halo', { footer: customFooter });
  assert.equal(out, `${DEFAULT_HEADER}\n${DEFAULT_DIVIDER}\nhalo\n\n${customFooter}`);
});

t('reset() forgets a chat cooldown', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now, cooldownMs: 60_000 });
  f.decorate('q@s.whatsapp.net', 'a');
  assert.equal(f.decorate('q@s.whatsapp.net', 'b'), 'b');
  f.reset('q@s.whatsapp.net');
  assert.ok(f.decorate('q@s.whatsapp.net', 'c').startsWith(DEFAULT_HEADER));
});

// ── stripSelfBanner: the model writing its own header ────────────────────────
t('stripSelfBanner removes a model-written header line', () => {
  assert.equal(stripSelfBanner('🤖 Jarvis - asisten otomatis Pahri\nHalo!'), 'Halo!');
  assert.equal(stripSelfBanner('🤖 *Jarvis* · asisten otomatis Pahri\n\nHalo!'), 'Halo!');
  assert.equal(stripSelfBanner('⚠️ Jarvis otomatis ya\nHalo!'), 'Halo!');
});

t('stripSelfBanner removes a model-written header + divider', () => {
  const text = '🤖 Jarvis - asisten otomatis Pahri\n━━━━━━━━━━━━━━━━━━━━\nHalo!';
  assert.equal(stripSelfBanner(text), 'Halo!');
});

t('stripSelfBanner removes a trailing "pesan otomatis" footer', () => {
  assert.equal(stripSelfBanner('Halo!\n\npesan otomatis dari Jarvis'), 'Halo!');
  assert.equal(stripSelfBanner('Halo!\n\n> _pesan otomatis dari Jarvis_'), 'Halo!');
});

t('stripSelfBanner leaves a normal message untouched', () => {
  assert.equal(stripSelfBanner('Halo, ada yang bisa dibantu?'), 'Halo, ada yang bisa dibantu?');
  // A mention of Jarvis mid-sentence is NOT a header line.
  assert.equal(stripSelfBanner('Iya, ini Jarvis yang bales ya.'), 'Iya, ini Jarvis yang bales ya.');
});

t('the formatter strips a model banner so the delivered shape has exactly one', () => {
  clock = 1_000_000;
  const f = createBannerFormatter({ now });
  const modelWrote = '🤖 Jarvis - asisten otomatis Pahri\nHalo!\n\npesan otomatis dari Jarvis';
  const out = f.decorate('62811@s.whatsapp.net', modelWrote);
  const headerCount = out.split(DEFAULT_HEADER).length - 1;
  assert.equal(headerCount, 1, 'exactly one header');
  assert.ok(out.endsWith(DEFAULT_FOOTER));
  assert.ok(out.includes('Halo!'));
  assert.equal((out.match(/pesan otomatis/gi) || []).length, 1, 'exactly one footer');
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
