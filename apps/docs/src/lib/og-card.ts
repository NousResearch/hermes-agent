import { flattenTree, type Root } from 'fumadocs-core/page-tree';
import { publicHref, splitLocalePath } from './urls.ts';

/** The site-wide share card, and the loop every page shares as og:video (og/design). */
export const SITE_CARD = '/img/og/docs.png';
// Discord caches what it fetched for a video URL, including a failed fetch; change `v` whenever
// docs.mp4 is re-rendered so link previews fetch the new file.
export const SITE_VIDEO = '/img/og/docs.mp4?v=2';

/** Characters the card fonts (Oswald, Mona Sans) draw: Latin text and common punctuation. Anything else,
 * such as CJK or arrows, would make next/og fetch a fallback font over the network at build time. */
const DRAWABLE = /^[\x20-\x7e\u00a0-\u00ff\u2013\u2014\u2018\u2019\u201c\u201d\u2026]*$/;
export const drawable = (text: string) => DRAWABLE.test(text);

/** The route segments of a page's card, or undefined when the page keeps the site-wide card: the docs
 * home, every translated page, and titles the card fonts cannot draw. */
export function pageCardSlug(pageUrl: string, title: string): string[] | undefined {
  const { locale, path } = splitLocalePath(pageUrl);
  if (locale !== 'en' || path === '/' || !drawable(title)) return undefined;
  return [...path.split('/').filter(Boolean), 'image.png'];
}

/** Where a page's card is served: /docs/og/<page>/image.png. */
export function pageCardHref(pageUrl: string, title: string): string | undefined {
  const slug = pageCardSlug(pageUrl, title);
  return slug && publicHref(`/og/${slug.join('/')}`);
}

/** The first placement owns the chip when a catalog appears under both Features and Reference. */
export function indexCardSections(tree: Root) {
  const sections = new Map<string, string>();
  for (const section of tree.children) {
    if (section.type !== 'folder' || typeof section.name !== 'string') continue;
    for (const page of flattenTree([section])) {
      const { path } = splitLocalePath(page.url);
      if (!sections.has(path)) sections.set(path, section.name);
    }
  }
  return (pagePath: string) => sections.get(`/${pagePath.replace(/^\/+|\/+$/g, '')}`);
}
