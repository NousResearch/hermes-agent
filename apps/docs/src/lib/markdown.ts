import { llms } from 'fumadocs-core/source/llms';
import { z } from 'zod';
import { source, type DocPage } from './source';
import { canonicalUrl } from './urls';

const fallbackMarkdown = z.string().optional();

export async function renderPage(page: DocPage) {
  const translated = page.locale === 'zh-Hans'
    ? fallbackMarkdown.parse((await page.data.load())._exports._markdownZh)
    : undefined;
  const body = translated ?? await page.data.getText('processed');
  const title = page.data.hasH1 ? '' : `# ${page.data.title}\n\n`;
  return `${title}${body.trimEnd() || page.data.description || ''}\n\nSource: ${canonicalUrl(page.url)}\n`;
}

export const markdown = llms(source, { renderPage });
