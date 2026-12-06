/**
 * Interactive WhatsApp messages for the Hermes bridge — native-flow buttons and
 * in-app WebView (cta_url) buttons.
 *
 * WHAT THIS ADDS
 * --------------
 * Ordinary text replies are fine for chat, but a few answers are genuinely
 * better as a *tappable* UI: "pilih mau yang mana", a link the user should open,
 * a small menu. WhatsApp renders those through `interactiveMessage` +
 * `nativeFlowMessage`, which Baileys exposes in its proto but ships NO
 * high-level helper for. This module is that helper.
 *
 * WHY IT IS OPT-IN AND DEFENSIVE
 * ------------------------------
 * Interactive messages are only rendered by recent WhatsApp clients. On an old
 * client (or WhatsApp Web in some states) the bubble can arrive EMPTY — the
 * user sees nothing at all. That is a worse failure than plain text, so:
 *
 *   - the whole feature is gated behind `WHATSAPP_INTERACTIVE_ENABLED`
 *     (default OFF), and
 *   - every send falls back to a plain text message if the interactive relay
 *     throws, so a failure degrades to text instead of silence.
 *
 * The payload shapes below follow the community-established native-flow layout
 * (buttonParamsJson is a JSON *string*, `name` is the flow action id). Kept
 * dependency-free and unit-testable so the payload builders can be asserted
 * without a live socket.
 */

/** Truthy-ish env parsing: undefined -> fallback; "0"/"false"/"off"/"no"/"" -> false. */
function envFlag(raw, fallback) {
  if (raw === undefined || raw === null || raw === '') return fallback;
  return !['0', 'false', 'off', 'no'].includes(String(raw).trim().toLowerCase());
}

export function parseInteractiveConfig(env = process.env) {
  const maxButtons = Number(env.WHATSAPP_INTERACTIVE_MAX_BUTTONS ?? 3);
  return {
    enabled: envFlag(env.WHATSAPP_INTERACTIVE_ENABLED, false),
    maxButtons: Number.isFinite(maxButtons) && maxButtons > 0 ? Math.min(maxButtons, 10) : 3,
  };
}

/**
 * Build one native-flow button descriptor.
 * @param {string} text   visible label
 * @param {string} id     value echoed back to the bot when tapped
 */
export function quickReplyButton(text, id) {
  return {
    name: 'quick_reply',
    buttonParamsJson: JSON.stringify({ display_text: String(text), id: String(id) }),
  };
}

/**
 * A button that opens a URL in the system browser (Chrome Custom Tabs on Android).
 * Note: WhatsApp Android does not render arbitrary HTML inside the chat bubble;
 * a cta_url button always leaves WhatsApp. Kept as the stable, predictable path.
 */
export function urlButton(text, url, { webview = false, merchant = false } = {}) {
  const params = { display_text: String(text), url: String(url) };
  if (webview) params.webview_presentation = 'FULL';
  if (merchant) params.merchant_url = String(url);
  return { name: 'cta_url', buttonParamsJson: JSON.stringify(params) };
}

/**
 * A button that opens a URL as an In-App WebView overlay INSIDE WhatsApp.
 *
 * Unlike `cta_url` (which hands the URL to the system browser), the
 * `open_webview` button type keeps the page inside WhatsApp. For it to render
 * the bubble must ALSO carry a `messageParamsJson` tap-target list — see
 * buildWebviewMessageParams(). Both the button shape and the tap-target list
 * were reverse-engineered from working WhatsApp messages and verified to
 * encode identically under the standard @whiskeysockets/baileys proto.
 */
export function webviewButton(text, url) {
  return {
    name: 'open_webview',
    buttonParamsJson: JSON.stringify({
      title: String(text),
      link: { in_app_webview: true, url: String(url) },
    }),
  };
}

/** URL behind an `open_webview` button (link.url), or '' if unreadable. */
export function webviewButtonUrl(button) {
  try {
    const params = JSON.parse(button?.buttonParamsJson || '{}');
    return params?.link?.url || params?.url || '';
  } catch {
    return '';
  }
}

/**
 * Build the `messageParamsJson` blob required for In-App WebView buttons.
 *
 * A bare `open_webview` button renders nothing: WhatsApp reads the tap-target
 * list to know which buttons open a sheet and which URL to load. Shape mirrors
 * what WhatsApp's own clients emit:
 *   { bottom_sheet, tap_target_configuration, tap_target_list[] }
 * Returns '{}' when no webview buttons are present.
 */
export function buildWebviewMessageParams(buttons = []) {
  const webviewButtons = buttons
    .map((btn, index) => ({ btn, index }))
    .filter(({ btn }) => btn?.name === 'open_webview');
  if (!webviewButtons.length) return '{}';

  const tapTargetList = webviewButtons.map(({ btn, index }) => ({
    canonical_url: webviewButtonUrl(btn),
    url_type: 'STATIC',
    button_index: index,
    tap_target_format: 1,
  }));

  return JSON.stringify({
    bottom_sheet: { in_thread_buttons_limit: 3, divider_indices: [] },
    tap_target_configuration: tapTargetList[0] ?? {},
    tap_target_list: tapTargetList,
  });
}

/**
 * A button that copies text to the clipboard (handy for codes / commands).
 */
export function copyButton(text, copyCode) {
  return {
    name: 'cta_copy',
    buttonParamsJson: JSON.stringify({ display_text: String(text), copy_code: String(copyCode) }),
  };
}

/**
 * A button that opens the dialer.
 */
export function callButton(text, phone) {
  return {
    name: 'cta_call',
    buttonParamsJson: JSON.stringify({ display_text: String(text), phone_number: String(phone) }),
  };
}

/**
 * A dropdown "list" button (native single_select). Tapping it opens a sheet of
 * rows instead of showing one button per option — the mobile-friendly way to
 * offer many choices (menus, pick-a-game, pick-a-quality).
 *
 * @param {string} text            label on the button itself
 * @param {Array<{id:string,title:string,description?:string}>} options
 */
export function listButton(text, options = []) {
  return {
    name: 'single_select',
    buttonParamsJson: JSON.stringify({
      title: String(text),
      sections: [{
        title: String(text),
        rows: options.map((o) => ({
          id: String(o.id),
          title: String(o.title),
          ...(o.description ? { description: String(o.description) } : {}),
        })),
      }],
    }),
  };
}

/**
 * Assemble the full `interactiveMessage` content object.
 * @param {object} opts
 * @param {string} opts.body      main text
 * @param {string} [opts.title]   bold header line
 * @param {string} [opts.footer]  small grey footer
 * @param {Array}  opts.buttons   button descriptors (see the helpers above)
 */
export function buildInteractiveContent({ body, title = '', footer = '', buttons = [] }) {
  return {
    body: { text: String(body ?? '') },
    footer: { text: String(footer ?? '') },
    header: title ? { title: String(title), hasMediaAttachment: false } : undefined,
    nativeFlowMessage: {
      buttons,
      // Non-'{}' only when an open_webview button is present: WhatsApp needs the
      // tap-target list to render an In-App WebView instead of throwing the URL
      // at the system browser.
      messageParamsJson: buildWebviewMessageParams(buttons),
    },
  };
}

/**
 * Build the `biz` binary node that MUST ride along with an interactive relay.
 *
 * Baileys' `relayMessage` alone is not enough: the WhatsApp server needs a
 * `biz` node whose child advertises `interactive/native_flow` so the client
 * renders the buttons. Without it the bubble arrives EMPTY. The shape mirrors
 * the node tree WhatsApp Web itself sends (see zq_baileys_helper's
 * `getButtonArgs`): a generic native-flow message uses
 * `biz → interactive{type:native_flow,v:1} → native_flow{v:9,name:mixed}`.
 *
 * @param {Array<{name?:string}>} buttons
 * @returns {object} additional node for `relayMessage(..., { additionalNodes })`
 */
export function buildInteractiveNodes(buttons = []) {
  const firstName = buttons[0]?.name;
  // Payment / order flows attach the flow name on `biz` itself.
  if (firstName === 'review_and_pay' || firstName === 'payment_info') {
    return { tag: 'biz', attrs: { native_flow_name: firstName === 'review_and_pay' ? 'order_details' : firstName } };
  }
  // In-App WebView buttons advertise the webview flow name so the client opens
  // a sheet instead of a browser tab.
  if (buttons.some((b) => b?.name === 'open_webview')) {
    return {
      tag: 'biz',
      attrs: {},
      content: [{
        tag: 'interactive',
        attrs: { type: 'native_flow', v: '1' },
        content: [{ tag: 'native_flow', attrs: { v: '9', name: 'webview' } }],
      }],
    };
  }
  // Everything else (quick_reply / cta_url / cta_copy / cta_call / mixed).
  return {
    tag: 'biz',
    attrs: {},
    content: [{
      tag: 'interactive',
      attrs: { type: 'native_flow', v: '1' },
      content: [{ tag: 'native_flow', attrs: { v: '9', name: 'mixed' } }],
    }],
  };
}

/**
 * Create the interactive sender bound to a live socket.
 *
 * @param {object} opts
 * @param {object} opts.sock            Baileys socket (needs .relayMessage + .sendMessage)
 * @param {object} opts.log             logger
 * @param {Function} [opts.now]         injectable clock
 * @param {Function} [opts.generateId]  injectable message-id maker
 */
export function createInteractiveSender({
  sock,
  baileys = null,
  enabled = false,
  maxButtons = 3,
  log = () => {},
  generateId = () => `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`,
} = {}) {
  const isOn = () => Boolean(enabled) && Boolean(sock);

  /**
   * Send an interactive message. Resolves to the sent message id, or `null`
   * when the feature is off / it failed (the caller then falls back to text).
   *
   * @param {object} opts
   * @param {boolean} [opts.force] send even when the feature is disabled —
   *        used only by the explicit self-test trigger, so an operator can
   *        verify that their WhatsApp client renders buttons while the feature
   *        stays OFF for ordinary replies.
   */
  async function send(chatId, { body, title, footer, buttons = [] }, { force = false, maxButtons: capOverride, quoted } = {}) {
    if (!force && !isOn()) return null;
    if (!sock) return null;
    const cap = Number.isFinite(capOverride) && capOverride > 0 ? Math.min(capOverride, 10) : maxButtons;
    const trimmed = buttons.slice(0, cap);
    if (!trimmed.length) return null;

    // generateWAMessageFromContent + relayMessage is the documented path for
    // interactive content; sendMessage() alone drops nativeFlowMessage. The
    // `biz` node is what actually makes the buttons render — see
    // buildInteractiveNodes().
    const content = buildInteractiveContent({ body, title, footer, buttons: trimmed });
    try {
      const generateWAMessageFromContent = baileys?.generateWAMessageFromContent;
      const proto = baileys?.proto;
      if (!generateWAMessageFromContent || !proto) return null;
      const msg = generateWAMessageFromContent(
        chatId,
        proto.Message.fromObject({ interactiveMessage: content }),
        { userJid: sock.user?.id, quoted },
      );
      await sock.relayMessage(chatId, msg.message, {
        messageId: msg.key.id,
        additionalNodes: [buildInteractiveNodes(trimmed)],
      });
      log(`[bridge] interactive message sent to ${chatId} (${trimmed.length} button(s))`);
      return msg.key.id;
    } catch (err) {
      log(`[bridge] interactive send failed, caller should fall back to text: ${err.message}`);
      return null;
    }
  }

  return { send, isEnabled: isOn, maxButtons: () => maxButtons, buildContent: buildInteractiveContent };
}

// ── Directive parsing ────────────────────────────────────────────────────────
//
// The model cannot call a socket, so it expresses "this reply wants buttons" as
// a line of text the bridge recognises and strips — the same idea as upstream's
// `MEDIA:<path>` tag. Grammar (one line, anywhere in the reply):
//
//   [[buttons: Label=id | Label=https://url | Label=copy:text | Label=list:id1:Title1,id2:Title2]]
//
// Everything is optional except the label. A bare `Label=value` is a quick-reply
// whose callback id is `value`. `=https://…` becomes a WebView-capable URL
// button, `=copy:…` a clipboard button, `=list:` a dropdown. Returns
// `{ text, buttons }` where `text` is the reply with the directive removed.

/** Locate the first `[[buttons: …]]` directive by string scan (linear, no regex). */
function findButtonDirective(raw) {
  let start = raw.indexOf('[[');
  while (start >= 0) {
    let p = start + 2;
    while (p < raw.length && /\s/.test(raw[p])) p += 1;
    if (raw.slice(p, p + 7).toLowerCase() === 'buttons') {
      p += 7;
      while (p < raw.length && /\s/.test(raw[p])) p += 1;
      if (raw[p] === ':') {
        p += 1;
        while (p < raw.length && /\s/.test(raw[p])) p += 1;
        const end = raw.indexOf(']]', p);
        if (end >= 0) return { start, bodyStart: p, end };
        return null;
      }
    }
    start = raw.indexOf('[[', start + 2);
  }
  return null;
}

/** Split the directive body on `|`, ignoring pipes inside `https://` or `list:`. */
function splitDirectiveItems(body) {
  const items = [];
  let depth = 0;
  let buf = '';
  for (const ch of String(body)) {
    if (ch === '(' || ch === '[') depth += 1;
    if (ch === ')' || ch === ']') depth = Math.max(0, depth - 1);
    if (ch === '|' && depth === 0) { items.push(buf); buf = ''; continue; }
    buf += ch;
  }
  if (buf.trim()) items.push(buf);
  return items.map((s) => s.trim()).filter(Boolean);
}

/**
 * Turn one `Label=spec` item into a native-flow button descriptor.
 * Returns null when the item is unusable (no label / no spec).
 */
export function directiveItemToButton(item) {
  const eq = item.indexOf('=');
  if (eq < 0) return null;
  const label = item.slice(0, eq).trim();
  const spec = item.slice(eq + 1).trim();
  if (!label || !spec) return null;

  if (/^https?:\/\//i.test(spec)) return urlButton(label, spec, { webview: true });
  if (/^copy:/i.test(spec)) return copyButton(label, spec.slice(5).trim());
  if (/^call:/i.test(spec)) return callButton(label, spec.slice(5).trim());
  if (/^list:/i.test(spec)) {
    const rows = spec.slice(5).split(',').map((r) => {
      const [id, ...titleParts] = r.split(':');
      const title = titleParts.join(':').trim() || id.trim();
      return { id: id.trim(), title };
    }).filter((r) => r.id);
    if (!rows.length) return null;
    return listButton(label, rows);
  }
  return quickReplyButton(label, spec);
}

/**
 * Parse an optional `[[buttons: …]]` directive out of a reply.
 *
 * @param {string} text
 * @returns {{ text: string, buttons: Array, hadDirective: boolean }}
 */
export function parseButtonDirective(text) {
  const raw = String(text ?? '');
  const m = findButtonDirective(raw);
  if (!m) return { text: raw, buttons: [], hadDirective: false };
  const buttons = splitDirectiveItems(raw.slice(m.bodyStart, m.end)).map(directiveItemToButton).filter(Boolean);
  const cleaned = (raw.slice(0, m.start) + raw.slice(m.end + 2)).replace(/\n{3,}/g, '\n\n').trim();
  return { text: cleaned, buttons, hadDirective: true };
}
