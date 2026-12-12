// Each English docs page's share card, rendered by next/og at export time: the page title, its
// top sidebar category and its description over the pre-rendered background (og/design).
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { ImageResponse } from 'next/og';
import { drawable, pageCardSlug, topSection } from '@/lib/og-card';
import { source } from '@/lib/source';

export const dynamic = 'force-static';

const assets = path.join(process.cwd(), 'og/assets');
const font = (file: string) => readFileSync(path.join(assets, 'fonts', file));
const background = `data:image/png;base64,${readFileSync(path.join(assets, 'page-bg.png')).toString('base64')}`;
const fonts = [
  { name: 'Oswald', data: font('oswald-300.ttf'), weight: 300 as const },
  { name: 'Mona Sans Condensed', data: font('mona-sans-condensed-500.ttf'), weight: 500 as const },
  { name: 'Mona Sans', data: font('mona-sans-400.ttf'), weight: 400 as const },
];

const INK = '#f2f2f2';
const NAVY = '#00002e';
const DEFAULT_DESCRIPTION = 'Hermes Agent documentation. The self-improving AI agent.';

function cards() {
  return source.getPages('en').flatMap((page) => {
    const slug = pageCardSlug(page.url, page.data.title);
    return slug ? [{ page, slug }] : [];
  });
}

export function generateStaticParams() {
  return cards().map(({ slug }) => ({ slug }));
}

/** Oswald Light averages about 0.42 em per character: one line from 168 px down to 96 px, else two
 * lines at up to 76 px, inside the 740 px title column left of the wing. */
function titleSize(title: string) {
  const oneLine = Math.floor(740 / (title.length * 0.42));
  return oneLine >= 96 ? Math.min(168, oneLine) : Math.max(56, Math.min(76, Math.floor(1480 / (title.length * 0.42))));
}

export async function GET(_request: Request, { params }: { params: Promise<{ slug: string[] }> }) {
  const key = (await params).slug.join('/');
  const card = cards().find(({ slug }) => slug.join('/') === key);
  if (!card) return new Response('Not found', { status: 404 });

  const { title } = card.page.data;
  const route = card.slug.slice(0, -1).join('/');
  const rawSection = topSection(route);
  const section = rawSection && rawSection.toLowerCase() !== title.toLowerCase() ? rawSection : undefined;
  const rawDescription = card.page.data.description?.trim();
  const description = rawDescription && drawable(rawDescription) ? rawDescription : DEFAULT_DESCRIPTION;
  const size = titleSize(title);

  return new ImageResponse(
    (
      <div style={{ width: 1200, height: 630, display: 'flex', position: 'relative', fontFamily: 'Mona Sans' }}>
        <img src={background} width={1200} height={630} style={{ position: 'absolute', top: 0, left: 0 }} />
        <div style={{ position: 'absolute', left: 100, top: 118, width: 1000, height: 320, display: 'flex', flexDirection: 'column', justifyContent: 'flex-end' }}>
          {section && (
            <div style={{ display: 'flex', alignSelf: 'flex-start', marginBottom: 'auto', background: INK, color: NAVY, fontFamily: 'Mona Sans Condensed', fontSize: 22, letterSpacing: 1.5, padding: '3px 10px', textTransform: 'uppercase' }}>
              {section}
            </div>
          )}
          <div style={{ display: 'flex', width: 740, marginLeft: -6, color: INK, fontFamily: 'Oswald', fontWeight: 300, fontSize: size, lineHeight: 1.02 }}>
            {title}
          </div>
          <div style={{ display: 'block', marginTop: 22, color: 'rgb(207,207,242)', fontSize: 29, lineHeight: 1.28, lineClamp: 2 }}>
            {description}
          </div>
        </div>
      </div>
    ),
    { width: 1200, height: 630, fonts },
  );
}
