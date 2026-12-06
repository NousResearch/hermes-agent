/**
 * Tests for wa_interactive.js — native-flow button builders.
 * Run: node wa_interactive.test.mjs
 */
import assert from 'node:assert/strict';
import {
  parseInteractiveConfig,
  quickReplyButton,
  urlButton,
  webviewButton,
  webviewButtonUrl,
  buildWebviewMessageParams,
  copyButton,
  callButton,
  listButton,
  buildInteractiveContent,
  buildInteractiveNodes,
  parseButtonDirective,
  createInteractiveSender,
} from './wa_interactive.js';
import { extractButtonResponse, extractBridgeEvent } from './bridge_helpers.js';

let pass = 0, fail = 0;
function t(name, fn) {
  try { fn(); pass += 1; console.log(`  ✓ ${name}`); }
  catch (e) { fail += 1; console.log(`  ✗ ${name} — ${e.message}`); }
}

t('config defaults: DISABLED, max 3 buttons', () => {
  const c = parseInteractiveConfig({});
  assert.equal(c.enabled, false);
  assert.equal(c.maxButtons, 3);
});

t('config enabled via env, clamped to <=10', () => {
  assert.equal(parseInteractiveConfig({ WHATSAPP_INTERACTIVE_ENABLED: '1' }).enabled, true);
  assert.equal(parseInteractiveConfig({ WHATSAPP_INTERACTIVE_MAX_BUTTONS: '99' }).maxButtons, 10);
});

t('quickReplyButton shape', () => {
  const b = quickReplyButton('Ya', 'yes');
  assert.equal(b.name, 'quick_reply');
  assert.deepEqual(JSON.parse(b.buttonParamsJson), { display_text: 'Ya', id: 'yes' });
});

t('urlButton without webview', () => {
  const b = urlButton('Buka', 'https://x.com');
  assert.equal(b.name, 'cta_url');
  assert.deepEqual(JSON.parse(b.buttonParamsJson), { display_text: 'Buka', url: 'https://x.com' });
});

t('urlButton with webview adds webview_presentation', () => {
  const b = urlButton('Play', 'https://youtu.be/x', { webview: true });
  const p = JSON.parse(b.buttonParamsJson);
  assert.equal(p.webview_presentation, 'FULL');
});

t('webviewButton uses open_webview with in_app_webview', () => {
  const b = webviewButton('🎵 Buka', 'https://udincloud.me/music.html?q=x');
  assert.equal(b.name, 'open_webview');
  const p = JSON.parse(b.buttonParamsJson);
  assert.equal(p.title, '🎵 Buka');
  assert.equal(p.link.in_app_webview, true);
  assert.equal(p.link.url, 'https://udincloud.me/music.html?q=x');
  assert.equal(webviewButtonUrl(b), 'https://udincloud.me/music.html?q=x');
});

t('buildWebviewMessageParams returns {} without webview buttons', () => {
  assert.equal(buildWebviewMessageParams([quickReplyButton('Ya', 'yes')]), '{}');
});

t('buildWebviewMessageParams builds the tap-target list', () => {
  const btns = [webviewButton('A', 'https://a.test/1'), webviewButton('B', 'https://b.test/2')];
  const p = JSON.parse(buildWebviewMessageParams(btns));
  assert.equal(p.tap_target_list.length, 2);
  assert.equal(p.tap_target_list[0].canonical_url, 'https://a.test/1');
  assert.equal(p.tap_target_list[1].canonical_url, 'https://b.test/2');
  assert.equal(p.tap_target_list[1].button_index, 1);
  assert.equal(p.tap_target_list[0].url_type, 'STATIC');
  assert.equal(p.tap_target_list[0].tap_target_format, 1);
  assert.equal(p.bottom_sheet.in_thread_buttons_limit, 3);
});

t('buildWebviewMessageParams sets only the real button indices', () => {
  const btns = [quickReplyButton('Ya', 'yes'), webviewButton('Buka', 'https://a.test/1')];
  const p = JSON.parse(buildWebviewMessageParams(btns));
  assert.equal(p.tap_target_list.length, 1);
  assert.equal(p.tap_target_list[0].button_index, 1);
});

t('buildInteractiveContent fills messageParamsJson for webview buttons', () => {
  const c = buildInteractiveContent({ body: 'x', buttons: [webviewButton('Buka', 'https://a.test/1')] });
  const p = JSON.parse(c.nativeFlowMessage.messageParamsJson);
  assert.equal(p.tap_target_list[0].canonical_url, 'https://a.test/1');
});

t('buildInteractiveNodes advertises webview flow', () => {
  const n = buildInteractiveNodes([webviewButton('Buka', 'https://a.test/1')]);
  assert.equal(n.content[0].content[0].attrs.name, 'webview');
});

t('buildInteractiveNodes keeps mixed flow for plain buttons', () => {
  const n = buildInteractiveNodes([quickReplyButton('Ya', 'yes')]);
  assert.equal(n.content[0].content[0].attrs.name, 'mixed');
});

t('copyButton shape', () => {
  const b = copyButton('Salin', 'ABC123');
  assert.deepEqual(JSON.parse(b.buttonParamsJson), { display_text: 'Salin', copy_code: 'ABC123' });
});

t('listButton shape (single_select with rows)', () => {
  const b = listButton('Pilih Game', [{ id: 'chess', title: 'Catur' }, { id: 'ttt', title: 'Tic-Tac-Toe', description: '3x3' }]);
  assert.equal(b.name, 'single_select');
  const p = JSON.parse(b.buttonParamsJson);
  assert.equal(p.sections[0].rows.length, 2);
  assert.equal(p.sections[0].rows[1].description, '3x3');
});

t('callButton shape', () => {
  const b = callButton('Telp', '+62812');
  assert.equal(b.name, 'cta_call');
  assert.equal(JSON.parse(b.buttonParamsJson).phone_number, '+62812');
});

t('buildInteractiveContent nests nativeFlowMessage', () => {
  const c = buildInteractiveContent({ body: 'pilih', title: 'Menu', footer: 'bot', buttons: [quickReplyButton('A','a')] });
  assert.equal(c.body.text, 'pilih');
  assert.equal(c.header.title, 'Menu');
  assert.equal(c.footer.text, 'bot');
  assert.equal(c.nativeFlowMessage.buttons.length, 1);
});

t('buildInteractiveContent omits header when no title', () => {
  const c = buildInteractiveContent({ body: 'x', buttons: [] });
  assert.equal(c.header, undefined);
});

t('buildInteractiveNodes: generic native-flow biz node', () => {
  const n = buildInteractiveNodes([quickReplyButton('a','a')]);
  assert.equal(n.tag, 'biz');
  assert.equal(n.content[0].tag, 'interactive');
  assert.equal(n.content[0].attrs.type, 'native_flow');
  assert.equal(n.content[0].content[0].tag, 'native_flow');
  assert.equal(n.content[0].content[0].attrs.name, 'mixed');
});

t('buildInteractiveNodes: payment flow uses native_flow_name on biz', () => {
  const n = buildInteractiveNodes([{ name: 'review_and_pay' }]);
  assert.equal(n.attrs.native_flow_name, 'order_details');
});

// ── sender behaviour ─────────────────────────────────────────────────────────
function fakeSock({ throwOnRelay = false } = {}) {
  const sent = [];
  return {
    user: { id: '628@s.whatsapp.net' },
    async relayMessage(jid, message, opts) {
      if (throwOnRelay) throw new Error('boom');
      sent.push({ jid, message, opts });
    },
    _sent: sent,
  };
}
const fakeBaileys = {
  generateWAMessageFromContent: (jid, message, options = {}) => ({
    key: { id: 'MSGID', remoteJid: jid },
    message,
    options,
  }),
  proto: { Message: { fromObject: (o) => o } },
};

t('sender returns null when disabled (caller falls back to text)', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: false });
  assert.equal(await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] }), null);
});

t('force:true bypasses the disabled flag (self-test path)', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: false });
  const id = await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] }, { force: true });
  assert.equal(id, 'MSGID');
  assert.equal(sock._sent.length, 1);
});

t('per-send maxButtons override caps at the given value', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: true, maxButtons: 1 });
  await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a'), quickReplyButton('b','b')] }, { maxButtons: 2 });
  const relayed = sock._sent[0].message.interactiveMessage.nativeFlowMessage.buttons;
  assert.equal(relayed.length, 2);
});

t('sender returns null when no buttons', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: true });
  assert.equal(await s.send('x@g.us', { body: 'hi', buttons: [] }), null);
});

t('sender relays and returns message id when enabled', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: true });
  const id = await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] });
  assert.equal(id, 'MSGID');
  assert.equal(sock._sent.length, 1);
});

t('sender caps buttons at maxButtons', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: true, maxButtons: 2 });
  await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a'), quickReplyButton('b','b'), quickReplyButton('c','c')] });
  const relayed = sock._sent[0].message.interactiveMessage.nativeFlowMessage.buttons;
  assert.equal(relayed.length, 2);
});

t('sender returns null (not throw) when relay fails -> text fallback', async () => {
  const sock = fakeSock({ throwOnRelay: true });
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: true });
  assert.equal(await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] }), null);
});

t('sender relays with the biz node attached', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: fakeBaileys, enabled: true });
  await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] });
  const nodes = sock._sent[0].opts.additionalNodes;
  assert.ok(Array.isArray(nodes) && nodes.length === 1);
  assert.equal(nodes[0].tag, 'biz');
});

t('sender forwards quoted message when passed in options', async () => {
  const sock = fakeSock();
  let capturedOptions = null;
  const customBaileys = {
    generateWAMessageFromContent: (jid, message, options = {}) => {
      capturedOptions = options;
      return { key: { id: 'MSGID', remoteJid: jid }, message };
    },
    proto: { Message: { fromObject: (o) => o } },
  };
  const s = createInteractiveSender({ sock, baileys: customBaileys, enabled: true });
  const fakeQuoted = { key: { id: 'ORIGINAL_MSG_ID' } };
  await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] }, { quoted: fakeQuoted });
  assert.equal(capturedOptions?.quoted?.key?.id, 'ORIGINAL_MSG_ID');
});

// ── directive parsing ────────────────────────────────────────────────────────
t('parseButtonDirective: no directive passes text through', () => {
  const r = parseButtonDirective('halo biasa aja');
  assert.equal(r.hadDirective, false);
  assert.equal(r.text, 'halo biasa aja');
  assert.equal(r.buttons.length, 0);
});

t('parseButtonDirective: quick-reply + url + copy', () => {
  const r = parseButtonDirective('Mau yang mana?\n[[buttons: Ya=yes | Buka=https://x.com | Salin=copy:ABC]]');
  assert.equal(r.hadDirective, true);
  assert.equal(r.text, 'Mau yang mana?');
  assert.equal(r.buttons.length, 3);
  assert.equal(r.buttons[0].name, 'quick_reply');
  assert.equal(r.buttons[1].name, 'cta_url');
  assert.equal(r.buttons[2].name, 'cta_copy');
});

t('parseButtonDirective: url button gets IN_APP webview', () => {
  const r = parseButtonDirective('[[buttons: Buka=https://youtu.be/x]]');
  assert.equal(JSON.parse(r.buttons[0].buttonParamsJson).webview_presentation, 'FULL');
});

t('parseButtonDirective: list spec builds single_select rows', () => {
  const r = parseButtonDirective('[[buttons: Pilih=list:catur:Catur,ttt:Tic-Tac-Toe]]');
  assert.equal(r.buttons[0].name, 'single_select');
  const rows = JSON.parse(r.buttons[0].buttonParamsJson).sections[0].rows;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].id, 'catur');
  assert.equal(rows[0].title, 'Catur');
});

t('parseButtonDirective: malformed items are dropped, not thrown', () => {
  const r = parseButtonDirective('[[buttons: == | Ya=yes]]');
  assert.equal(r.buttons.length, 1);
});

t('parseButtonDirective: strips the directive from the text', () => {
  const r = parseButtonDirective('Halo!\n\n[[buttons: Ya=yes]]\n\nditunggu ya');
  assert.ok(!r.text.includes('[[buttons'));
  assert.ok(r.text.includes('Halo!'));
  assert.ok(r.text.includes('ditunggu ya'));
});

t('sender returns null when baileys primitives are missing', async () => {
  const sock = fakeSock();
  const s = createInteractiveSender({ sock, baileys: null, enabled: true });
  assert.equal(await s.send('x@g.us', { body: 'hi', buttons: [quickReplyButton('a','a')] }), null);
});

t('extractButtonResponse: nativeFlow quick_reply extracted cleanly', () => {
  const msg = {
    interactiveResponseMessage: {
      body: { text: 'Agak Laen (komedi)' },
      nativeFlowResponseMessage: {
        name: 'quick_reply',
        paramsJson: JSON.stringify({ id: 'agaklaen', display_text: 'Agak Laen (komedi)' }),
        version: 1,
      },
    },
  };
  const r = extractButtonResponse(msg);
  assert.equal(r.selectedId, 'agaklaen');
  assert.equal(r.text, 'agaklaen');
});

t('extractButtonResponse: buttonsResponseMessage extracted cleanly', () => {
  const msg = {
    buttonsResponseMessage: {
      selectedButtonId: 'btn_yes',
      selectedDisplayText: 'Ya',
    },
  };
  const r = extractButtonResponse(msg);
  assert.equal(r.selectedId, 'btn_yes');
});

t('extractBridgeEvent: interactiveResponseMessage produces body and isButtonResponse', async () => {
  const msg = {
    key: { id: 'btn_msg_1', remoteJid: '123@s.whatsapp.net', fromMe: false },
    message: {
      interactiveResponseMessage: {
        body: { text: 'Pilihan 1' },
        nativeFlowResponseMessage: {
          name: 'quick_reply',
          paramsJson: JSON.stringify({ id: 'opt_1' }),
        },
      },
    },
  };
  const ev = await extractBridgeEvent({ msg, chatId: '123@s.whatsapp.net', senderId: '123@s.whatsapp.net' });
  assert.equal(ev.body, 'opt_1');
  assert.equal(ev.isButtonResponse, true);
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
