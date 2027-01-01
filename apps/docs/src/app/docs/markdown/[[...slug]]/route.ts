import { markdown } from '@/lib/markdown';
import { source } from '@/lib/source';
import { toLocale } from '@/lib/urls';

interface Context { params: Promise<{ slug?: string[] }> }

export async function GET(_request: Request, { params }: Context) {
  const { slug = [] } = await params;
  const locale = toLocale(slug[0]);
  const slugs = locale === 'en' ? slug : slug.slice(1);
  const page = source.getPage(slugs.length === 1 && slugs[0] === 'index' ? [] : slugs, locale);
  if (!page) return new Response('Page not found', { status: 404 });
  return new Response(await markdown.page(page), {
    headers: {
      'Content-Type': 'text/markdown; charset=utf-8',
      'Content-Language': toLocale(page.path.split('/', 1)[0]),
      Vary: 'Accept',
    },
  });
}
