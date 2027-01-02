import { markdown } from '@/lib/markdown';
import { source } from '@/lib/source';

interface Context { params: Promise<{ slug?: string[] }> }

export async function GET(_request: Request, { params }: Context) {
  const { slug = [] } = await params;
  const locale = slug[0] === 'zh-Hans' ? 'zh-Hans' : 'en';
  const slugs = locale === 'en' ? slug : slug.slice(1);
  const page = source.getPage(slugs.length === 1 && slugs[0] === 'index' ? [] : slugs, locale);
  if (!page) return new Response('Page not found', { status: 404 });
  return new Response(await markdown.page(page), {
    headers: {
      'Content-Type': 'text/markdown; charset=utf-8',
      'Content-Language': page.path.startsWith('zh-Hans/') ? 'zh-Hans' : 'en',
      Vary: 'Accept',
    },
  });
}
