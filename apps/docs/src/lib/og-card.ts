import navigation from './navigation-data.ts';
import type { NavigationItem } from './navigation-types';
import { publicHref, splitLocalePath } from './urls.ts';

/** The site-wide share card, and the loop every page shares as og:video (og/design). */
export const SITE_CARD = '/img/og/docs.png';
export const SITE_VIDEO = '/img/og/docs.mp4';

/** Characters the card fonts (Oswald, Mona Sans) draw: Latin text and common punctuation. Anything else,
 * such as CJK or arrows, would make next/og fetch a fallback font over the network at build time. */
const DRAWABLE = /^[\x20-\x7e\u00a0-\u00ff\u2013\u2014\u2018\u2019\u201c\u201d\u2026]*$/;
export const drawable = (text: string) => DRAWABLE.test(text);

/** The route segments of a page's card, or undefined when the page keeps the site-wide card: the docs
 * home, every zh-Hans page, and titles the card fonts cannot draw. */
export function pageCardSlug(pageUrl: string, title: string): string[] | undefined {
  const { locale, path } = splitLocalePath(pageUrl);
  if (locale !== 'en' || path === '/' || !drawable(title)) return undefined;
  return [...path.split('/').filter(Boolean), 'image.png'];
}

/** Where a page's card is served: /docs/og/<page>/image.png (src/app/og/[...slug]/route.tsx). */
export function pageCardHref(pageUrl: string, title: string): string | undefined {
  const slug = pageCardSlug(pageUrl, title);
  return slug && publicHref(`/og/${slug.join('/')}`);
}

function contains(item: NavigationItem, id: string): boolean {
  if (typeof item === 'string') return item === id;
  if (item.type === 'doc') return item.id === id;
  if (item.type === 'link') return false;
  return item.link?.id === id || item.items.some((child) => contains(child, id));
}

/** The top-level sidebar category a page sits in, for its card's section chip. */
export function topSection(pagePath: string, items: NavigationItem[] = navigation.docs): string | undefined {
  const id = pagePath.replace(/^\/+|\/+$/g, '');
  for (const item of items) {
    if (typeof item === 'string' || item.type !== 'category') continue;
    if (contains(item, id) || contains(item, `${id}/index`)) return item.label;
  }
  return undefined;
}
