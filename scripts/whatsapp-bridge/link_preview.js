// Link cards for outbound text. Baileys can build them only through link-preview-js, whose 3.x range (the one
// Baileys accepts) has open SSRF advisories, so the bridge builds the card itself and hands it over as `linkPreview`.
// Baileys skips its own lookup whenever that key is present, null included.
import dns from 'dns';
import http from 'http';
import https from 'https';
import net from 'net';

const DEADLINE_MS = 4000;
const MAX_REDIRECTS = 4;
const MAX_HTML_BYTES = 1536 * 1024; // YouTube puts its title about 840 KB in.
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
const THUMBNAIL_WIDTH = 192;
const USER_AGENT = 'Mozilla/5.0 (compatible; HermesLinkPreview/1.0)';

const nonPublic = new net.BlockList();
for (const [address, prefix] of [
  ['0.0.0.0', 8], ['10.0.0.0', 8], ['100.64.0.0', 10], ['127.0.0.0', 8], ['169.254.0.0', 16], ['172.16.0.0', 12],
  ['192.0.0.0', 24], ['192.168.0.0', 16], ['198.18.0.0', 15], ['224.0.0.0', 4], ['240.0.0.0', 4],
]) nonPublic.addSubnet(address, prefix, 'ipv4');
// Teredo and 6to4 wrap an IPv4 address that could be a private one.
nonPublic.addSubnet('2001::', 32, 'ipv6');
nonPublic.addSubnet('2002::', 16, 'ipv6');
const globalV6 = new net.BlockList();
globalV6.addSubnet('2000::', 3, 'ipv6');

export function isPublicAddress(address) {
  const family = net.isIP(address);
  if (family === 4) return !nonPublic.check(address, 'ipv4');
  return family === 6 && globalV6.check(address, 'ipv6') && !nonPublic.check(address, 'ipv6');
}

// Runs at connect time, so the address that was checked is the address that is used: a second DNS answer cannot move
// the request. One private answer refuses the host.
export function publicLookup(hostname, options, callback, resolve = dns.lookup) {
  resolve(hostname, { ...options, all: true }, (error, addresses) => {
    if (error) return callback(error);
    if (!addresses.length || !addresses.every(({ address }) => isPublicAddress(address))) {
      return callback(new Error('link preview: host is not public'));
    }
    return options.all ? callback(null, addresses) : callback(null, addresses[0].address, addresses[0].family);
  });
}

/** First https link in the text, without the punctuation or markup that follows it in a sentence. */
export function firstLink(text) {
  const link = text.match(/https:\/\/[^\s<>"]+/)?.[0].replace(/[.,;:!?'*_~)\]}]+$/, '');
  return link && URL.canParse(link) ? link : null;
}

/** A sign-in or one-time link may be spent by whoever opens it first, so a link carrying a code is never opened. */
export function carriesCode(link) {
  const url = new URL(link);
  if (url.username || url.password) return true;
  if (/[?&#](?:[\w-]*(?:token|code|secret|signature|ticket)|otp|key|sig|auth|b)=/i.test(url.search + url.hash)) return true;
  if (/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-/i.test(link)) return true;
  return (url.pathname + url.search + url.hash).split(/[^A-Za-z0-9_-]+/).some(part =>
    part.split('-').some(word => word.length >= 16 && /\d/.test(word) && /[A-Za-z]/.test(word)));
}

function get(link, { signal, accept, maxBytes, stopAt, lookup, redirects = MAX_REDIRECTS }) {
  return new Promise((resolve, reject) => {
    const url = new URL(link);
    const client = { 'https:': https, 'http:': http }[url.protocol];
    const host = url.hostname.replace(/^\[|\]$/g, '');
    // An address written into the link never reaches `lookup`.
    if (!client || (net.isIP(host) && !isPublicAddress(host))) return reject(new Error('link preview: refused address'));
    const headers = { 'user-agent': USER_AGENT, accept, 'accept-encoding': 'identity' };
    const request = client.get(url, { signal, lookup, headers }, response => {
      const { statusCode, headers: got } = response;
      if (statusCode >= 300 && statusCode < 400 && got.location) {
        response.destroy();
        if (!redirects || !URL.canParse(got.location, url)) return reject(new Error('link preview: bad redirect'));
        const next = new URL(got.location, url).href;
        return resolve(get(next, { signal, accept, maxBytes, stopAt, lookup, redirects: redirects - 1 }));
      }
      const type = got['content-type'] || '';
      if (statusCode !== 200 || !type.startsWith(accept.split('*')[0]) || (got['content-encoding'] || 'identity') !== 'identity') {
        response.destroy();
        return reject(new Error('link preview: unusable response'));
      }
      const chunks = [];
      let size = 0;
      const done = () => resolve({ body: Buffer.concat(chunks), type, url: url.href });
      response.on('data', chunk => {
        chunks.push(chunk);
        size += chunk.length;
        if (stopAt && (size >= maxBytes || chunk.includes(stopAt))) { done(); response.destroy(); }
        else if (size > maxBytes) { reject(new Error('link preview: too large')); response.destroy(); }
      });
      response.on('end', done);
      response.on('error', reject);
      return undefined;
    });
    request.on('error', reject);
    return undefined;
  });
}

const NAMED = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
const clean = (value, limit) => value
  .replace(/&(?:#(\d{1,7})|#x([0-9a-f]{1,6})|(\w{2,6}));/gi, (whole, dec, hex, name) => {
    if (name) return NAMED[name.toLowerCase()] ?? whole;
    const point = dec ? Number(dec) : parseInt(hex, 16);
    return point > 0 && point <= 0x10ffff ? String.fromCodePoint(point) : '';
  })
  .replace(/\s+/g, ' ').trim().slice(0, limit);

export function readCard(html) {
  const meta = {};
  for (const [tag] of html.matchAll(/<meta\s[^>]{1,4000}>/gi)) {
    const attribute = {};
    for (const [, name, , double, single, bare] of tag.matchAll(/([a-z-]{1,20})=("([^"]*)"|'([^']*)'|([^\s"'>]+))/gi)) {
      attribute[name.toLowerCase()] = double ?? single ?? bare;
    }
    const key = (attribute.property || attribute.name || '').toLowerCase();
    if (key && attribute.content && !(key in meta)) meta[key] = attribute.content;
  }
  const title = meta['og:title'] || meta['twitter:title'] || html.match(/<title[^>]{0,200}>([^<]{1,2000})/i)?.[1] || '';
  return {
    title: clean(title, 300),
    description: clean(meta['og:description'] || meta['twitter:description'] || meta.description || '', 500),
    image: clean(meta['og:image:secure_url'] || meta['og:image'] || meta['twitter:image'] || '', 2000),
  };
}

async function thumbnail(image, base, options) {
  if (!image || !URL.canParse(image, base)) return undefined;
  const { body } = await get(new URL(image, base).href, { ...options, accept: 'image/*', maxBytes: MAX_IMAGE_BYTES });
  const { default: sharp } = await import('sharp');
  return sharp(body, { limitInputPixels: 40_000_000 }).resize(THUMBNAIL_WIDTH).flatten({ background: '#fff' }).jpeg({ quality: 60 }).toBuffer();
}

/** The `linkPreview` value Baileys sends as a card, or null when the link has none or must not be opened. */
export async function buildLinkPreview(text, { lookup = publicLookup, deadlineMs = DEADLINE_MS } = {}) {
  const link = firstLink(text);
  if (!link || carriesCode(link)) return null;
  const options = { signal: AbortSignal.timeout(deadlineMs), lookup };
  try {
    const page = await get(link, { ...options, accept: 'text/html', maxBytes: MAX_HTML_BYTES, stopAt: '</head>' });
    const charset = page.type.match(/charset="?([\w-]+)/i)?.[1] || 'utf-8';
    const { title, description, image } = readCard(new TextDecoder(charset).decode(page.body));
    if (!title) return null;
    const jpegThumbnail = await thumbnail(image, page.url, options).catch(() => undefined);
    return { 'canonical-url': link, 'matched-text': link, title, description, jpegThumbnail };
  } catch {
    return null; // The card is optional; the message is not.
  }
}

// A streamed reply is edited many times with the same link in it, so recent answers are kept, misses included.
export function rememberLinks(build = buildLinkPreview, { keep = 50, forMs = 10 * 60 * 1000, now = Date.now } = {}) {
  const recent = new Map();
  return text => {
    const link = firstLink(text);
    if (!link) return Promise.resolve(null);
    const known = recent.get(link);
    if (known && now() - known.at < forMs) return known.card;
    const card = build(link);
    recent.delete(link);
    recent.set(link, { at: now(), card });
    if (recent.size > keep) recent.delete(recent.keys().next().value);
    return card;
  };
}

const recentLinkPreview = rememberLinks();

export async function withLinkPreview(payload, build = recentLinkPreview) {
  if (typeof payload?.text !== 'string' || payload.linkPreview !== undefined) return payload;
  return { ...payload, linkPreview: await build(payload.text) };
}
