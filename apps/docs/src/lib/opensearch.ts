import { SITE_URL, canonicalUrl, localizedHref, publicHref, type Locale } from './urls.ts';

const SHORT_NAME = 'Hermes Agent';
const DESCRIPTION = 'Search Hermes Agent';

function escapeXml(value: string) {
  return value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
}

export function openSearchXml(locale: Locale = 'en') {
  const home = canonicalUrl(localizedHref('/', locale));
  const favicon = new URL(publicHref('/img/favicon.ico'), SITE_URL).href;
  const searchPage = canonicalUrl(localizedHref('/search', locale));
  const descriptor = canonicalUrl(localizedHref('/opensearch.xml', locale));
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<OpenSearchDescription xmlns="http://a9.com/-/spec/opensearch/1.1/"',
    '                       xmlns:moz="http://www.mozilla.org/2006/browser/search/">',
    `  <ShortName>${escapeXml(SHORT_NAME)}</ShortName>`,
    `  <Description>${escapeXml(DESCRIPTION)}</Description>`,
    '  <InputEncoding>UTF-8</InputEncoding>',
    `  <Image width="16" height="16" type="image/x-icon">${escapeXml(favicon)}</Image>`,
    `  <Url type="text/html" method="get" template="${escapeXml(`${searchPage}?q={searchTerms}`)}"/>`,
    `  <Url type="application/opensearchdescription+xml" rel="self" template="${escapeXml(descriptor)}" />`,
    `  <moz:SearchForm>${escapeXml(home)}</moz:SearchForm>`,
    '</OpenSearchDescription>',
    '',
  ].join('\n');
}
