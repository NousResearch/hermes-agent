import { createMcpHandler, McpServer } from '@modelcontextprotocol/server';
import { registerSearchTool, registerSourceTools } from 'fumadocs-core/mcp';
import { createI18nSearchAPI } from 'fumadocs-core/search/server';
import { i18n } from '@/lib/i18n';
import { markdown } from '@/lib/markdown';
import { source } from '@/lib/source';
import { canonicalUrl } from '@/lib/urls';

const pages = source.getPages();
const paths = new Map(pages.map((page) => [canonicalUrl(page.url), page.url]));
const docs: typeof source = {
  ...source,
  getPageByUrl: (url, language) => source.getPageByUrl(paths.get(url) ?? url, language),
};
const index = pages.map((page) => markdown.indexNode({ type: 'page', name: page.data.title, url: page.url })).join('\n');
const search = createI18nSearchAPI('simple', {
  i18n,
  indexes: pages.map((page) => ({
    url: page.url, title: page.data.title, locale: page.locale ?? i18n.defaultLanguage, content: page.data.description ?? '',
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
