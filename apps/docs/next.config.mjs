import { createMDX } from 'fumadocs-mdx/next';
import { withMicrofrontends } from '@vercel/microfrontends/next/config';
import { redirects } from './redirects.mjs';

const withMDX = createMDX();

const config = withMDX({
  agentRules: false,
  skipProxyUrlNormalize: true,
  trailingSlash: false,
  images: { unoptimized: true },
  reactStrictMode: true,
  serverExternalPackages: ['shiki', 'fumadocs-mdx'],
  outputFileTracingRoot: import.meta.dirname,
  turbopack: { root: import.meta.dirname },
  outputFileTracingExcludes: { '/docs/**': ['./public/**', './tests/**', './og/design/**'] },
  redirects,
  async rewrites() {
    return [
      { source: '/docs/img/:path*', destination: '/img/:path*' },
      { source: '/docs/fonts/:path*', destination: '/fonts/:path*' },
      { source: '/docs/search-config.json', destination: '/search-config.json' },
      { source: '/docs/opensearch.xml', destination: '/docs/en/opensearch.xml' },
      { source: '/docs/zh-Hans/sitemap.xml', destination: '/docs/sitemap.xml' },
      { source: '/docs/zh-Hans/llms.txt', destination: '/docs/llms.txt' },
      { source: '/docs/zh-Hans/llms-full.txt', destination: '/docs/llms-full.txt' },
    ];
  },
  async headers() {
    return [{
      source: '/docs/:path*',
      missing: [{ type: 'host', value: 'hermesagent\\.com' }],
      headers: [{ key: 'X-Robots-Tag', value: 'noindex, nofollow' }],
    }, {
      source: '/docs/:path*',
      headers: [{
        key: 'Content-Security-Policy',
        value: [
          "default-src 'self'", "base-uri 'self'", "object-src 'none'",
          "frame-ancestors 'self' file: http://127.0.0.1:* http://localhost:*",
          "script-src 'self' 'unsafe-inline' https://vercel.live https://*.googletagmanager.com https://www.googleadservices.com https://googleads.g.doubleclick.net",
          "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
          "img-src 'self' data: blob: https:", "font-src 'self' data: https:",
          "media-src 'self' https://nousresearch.github.io https://hermes-assets.nousresearch.com",
          "connect-src 'self' https://nousresearch.github.io https://*.algolia.net https://*.algolianet.com https://vercel.live https://*.google-analytics.com https://*.analytics.google.com https://*.googletagmanager.com https://www.google.com https://*.googleadservices.com https://*.doubleclick.net",
          "frame-src 'self' https://www.youtube.com https://www.youtube-nocookie.com https://vercel.live https://www.googletagmanager.com",
          "worker-src 'self' blob:",
        ].join('; '),
      }],
    }];
  },
});

export default process.env.VERCEL || process.env.VC_MICROFRONTENDS_CONFIG
  ? withMicrofrontends(config, { appName: 'hermes-docs' })
  : { ...config, assetPrefix: '/docs' };