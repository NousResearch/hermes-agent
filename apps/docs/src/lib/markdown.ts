import { llms } from 'fumadocs-core/source/llms';
import { source, type DocPage } from './source';
import { canonicalUrl } from './urls';

export async function renderPage(page: DocPage) {
  const body = await page.data.getText('processed');
  const title = page.data.hasH1 ? '' : `# ${page.data.title}\n\n`;
  return `${title}${body.trimEnd() || page.data.description || ''}\n\nSource: ${canonicalUrl(page.url)}\n`;
}

export const markdown = llms(source, { renderPage });
