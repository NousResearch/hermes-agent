import { createI18nMiddleware } from 'fumadocs-core/i18n/middleware';
import Negotiator from 'negotiator';
import { NextResponse, type NextFetchEvent, type NextRequest } from 'next/server';
import { i18n } from '@/lib/i18n';
import { DOCS_BASE_PATH, LEGACY_SITE_URL, SITE_URL, splitLocalePath } from '@/lib/urls';

const machineFiles = new Set(['/sitemap.xml', '/llms.txt', '/llms-full.txt']);

const localize = createI18nMiddleware({
  ...i18n,
  format: {
    get: (url) => url.pathname.split('/')[2],
    add(url, lang) {
      const target = new URL(url);
      target.pathname = `${DOCS_BASE_PATH}/${lang}${url.pathname.slice(DOCS_BASE_PATH.length)}`;
      return target;
    },
    remove(url) {
      const target = new URL(url);
      target.pathname = url.pathname.replace(/^\/docs\/en(?=\/|$)/, DOCS_BASE_PATH);
      return target;
    },
  },
});

function prefersMarkdown(request: NextRequest) {
  const accept = request.headers.get('accept') ?? '';
  return !request.headers.has('rsc') && /\btext\/markdown\b/i.test(accept) &&
    new Negotiator({ headers: { accept } }).mediaType(['text/html', 'text/markdown']) === 'text/markdown';
}

export async function proxy(request: NextRequest, event: NextFetchEvent) {
  const url = new URL(request.url);
  const { pathname, search, searchParams } = url;
  if (request.method !== 'GET' && request.method !== 'HEAD') return NextResponse.next();
  const { path, locale } = splitLocalePath(pathname);
  if (machineFiles.has(path) || /^\/(api|oauth)(\/|$)/.test(path)) return NextResponse.next();
  if (request.headers.get('host') === new URL(LEGACY_SITE_URL).host && !searchParams.has('embed')) {
    return NextResponse.redirect(new URL(pathname + search, SITE_URL), 301);
  }

  // NextURL canonicalizes loopback IPs to localhost, which turns internal rewrites into a second request.
  request.nextUrl.host = url.host;
  if (path === '/search' || /^\/en(?:\/|$)/.test(path)) return localize(request, event);
  const slug = path.replace(/\.md$/, '');
  if (!/^\/(?:index|user-stories|(?:developer-guide|getting-started|guides|integrations|reference|user-guide)(?:\/[\w-]+)*)?$/.test(slug)) {
    return NextResponse.next();
  }

  if (path !== slug || prefersMarkdown(request)) {
    const prefix = locale === i18n.defaultLanguage ? '' : `/${locale}`;
    const article = slug === '/' || slug === '/index' ? '' : slug;
    url.pathname = `${DOCS_BASE_PATH}/markdown${prefix}${article}`;
    return NextResponse.rewrite(url, { headers: { Vary: 'Accept' } });
  }
  const response = await localize(request, event);
  // Next replaces Vary on HTML with its own RSC fields. Intermediaries must revalidate before reuse.
  response?.headers.set('Cache-Control', 'public, max-age=0, must-revalidate');
  response?.headers.append('Vary', 'Accept');
  return response;
}

export const config = { matcher: '/docs/:path*' };
