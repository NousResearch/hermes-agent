import { createMcpHandler, McpServer } from '@modelcontextprotocol/server';
import { registerSearchTool, registerSourceTools } from 'fumadocs-core/mcp';
import { createI18nSearchAPI } from 'fumadocs-core/search/server';
import { i18n } from '@/lib/i18n';
import { markdown } from '@/lib/markdown';
import { source } from '@/lib/source';
import { canonicalUrl } from '@/lib/urls';

// get_page uses exact loader keys; clients see the public paths from list_pages and search.
const pages = source.getPages().map((page) => {
  const canonical = canonicalUrl(page.url);
  return { page, canonical, url: new URL(canonical).pathname };
});
const keys = new Map(pages.flatMap(({ page, canonical, url }) => [[canonical, page.url], [url, page.url]] as const));
const docs = {
  ...source,
  getPageByUrl: (url: string) => source.getPageByUrl(keys.get(url) ?? url),
};
const index = pages.map(({ page, url }) => markdown.indexNode({ type: 'page', name: page.data.title, url })).join('\n');
const search = createI18nSearchAPI('simple', {
  i18n,
  indexes: pages.map(({ page, url }) => ({
    url, title: page.data.title, locale: page.locale ?? i18n.defaultLanguage, content: page.data.description ?? '',
  })),
});

const handler = createMcpHandler(() => {
  const server = new McpServer({ name: 'hermes-agent-docs', version: '1.0.0' });
  registerSourceTools(server, docs, { ...markdown, index: () => index });
  registerSearchTool(server, search);
  return server;
});

// Browsers following old article links use GET; MCP clients send JSON-RPC via POST.
export function GET(request: Request) {
  if (request.headers.get('accept')?.includes('text/html')) {
    return Response.redirect(canonicalUrl('/user-guide/features/mcp'), 301);
  }
  return new Response(null, { status: 405, headers: { Allow: 'POST' } });
}

export function POST(request: Request) {
  return handler.fetch(request);
}
