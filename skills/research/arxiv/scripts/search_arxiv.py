#!/usr/bin/env python3
"""Search arXiv and display results in a clean format.

Usage:
    python search_arxiv.py "GRPO reinforcement learning"
    python search_arxiv.py "GRPO reinforcement learning" --max 10
    python search_arxiv.py "GRPO reinforcement learning" --sort date
    python search_arxiv.py --author "Yann LeCun" --max 5
    python search_arxiv.py --category cs.AI --sort date --max 10
    python search_arxiv.py --id 2402.03300
    python search_arxiv.py --id 2402.03300,2401.12345 --metadata  # compact JSON Lines
"""
import json
import re
import sys
import urllib.request
import urllib.parse

try:  # hardened parser wherever defusedxml is installed (every Hermes environment)
    from defusedxml.ElementTree import fromstring as _xml_fromstring
except ImportError:  # a bare Python: stdlib, which never fetches external entities
    from xml.etree.ElementTree import fromstring as _xml_fromstring

NS = {'a': 'http://www.w3.org/2005/Atom'}

def search(query=None, author=None, category=None, ids=None, max_results=None, sort="relevance", metadata=False):
    params = {}
    requested = [p.strip() for p in ids.split(',')] if ids else []
    if max_results is None:
        max_results = len(requested) or 5
    
    if ids:
        params['id_list'] = urllib.parse.quote(','.join(requested), safe=',/')
    else:
        parts = []
        if query:
            parts.append(f'all:{urllib.parse.quote(query)}')
        if author:
            parts.append(f'au:{urllib.parse.quote(author)}')
        if category:
            parts.append(f'cat:{category}')
        if not parts:
            print("Error: provide a query, --author, --category, or --id")
            sys.exit(1)
        params['search_query'] = '+AND+'.join(parts)
    
    params['max_results'] = str(max_results)
    
    sort_map = {"relevance": "relevance", "date": "submittedDate", "updated": "lastUpdatedDate"}
    params['sortBy'] = sort_map.get(sort, sort)
    params['sortOrder'] = 'descending'
    
    url = "https://export.arxiv.org/api/query?" + "&".join(f"{k}={v}" for k, v in params.items())
    
    req = urllib.request.Request(url, headers={'User-Agent': 'HermesAgent/1.0'})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = resp.read()
    
    root = _xml_fromstring(data)  # noqa: S314 -- defusedxml when installed; the stdlib fallback runs only on a Python without it
    entries = root.findall('a:entry', NS)
    
    if metadata:
        found = set()
        for entry in entries:
            paper_id = entry.findtext('a:id', '', NS).strip().split('/abs/')[-1]
            title = ' '.join(entry.findtext('a:title', '', NS).split())
            published = entry.findtext('a:published', '', NS)[:10]
            author = entry.findtext('a:author/a:name', '', NS).strip()
            if not all((paper_id, title, author, published)) or paper_id.startswith(('http:', 'https:')):
                sys.exit('Incomplete or error entry in arXiv response')
            found.update((paper_id, re.sub(r'v[0-9]+$', '', paper_id)))
            print(json.dumps(dict(id=paper_id, title=title, first_author=author, published=published),
                             ensure_ascii=False, separators=(',', ':')))
        missing = [p for p in requested if p not in found]
        if missing:
            print('Missing arXiv IDs: ' + ', '.join(missing), file=sys.stderr)
            sys.exit(1)
        return

    if not entries:
        print("No results found.")
        return
    
    total = root.find('{http://a9.com/-/spec/opensearch/1.1/}totalResults')
    if total is not None:
        print(f"Found {total.text} results (showing {len(entries)})\n")
    
    for i, entry in enumerate(entries):
        title = entry.find('a:title', NS).text.strip().replace('\n', ' ')
        raw_id = entry.find('a:id', NS).text.strip()
        full_id = raw_id.split('/abs/')[-1] if '/abs/' in raw_id else raw_id
        arxiv_id = re.sub(r'v[0-9]+$', '', full_id)  # base ID for links
        published = entry.find('a:published', NS).text[:10]
        updated = entry.find('a:updated', NS).text[:10]
        authors = ', '.join(a.find('a:name', NS).text for a in entry.findall('a:author', NS))
        summary = entry.find('a:summary', NS).text.strip().replace('\n', ' ')
        cats = ', '.join(c.get('term') for c in entry.findall('a:category', NS))
        
        version = full_id[len(arxiv_id):] if full_id != arxiv_id else ""
        print(f"{i+1}. {title}")
        print(f"   ID: {arxiv_id}{version} | Published: {published} | Updated: {updated}")
        print(f"   Authors: {authors}")
        print(f"   Categories: {cats}")
        print(f"   Abstract: {summary[:300]}{'...' if len(summary) > 300 else ''}")
        print(f"   Links: https://arxiv.org/abs/{arxiv_id} | https://arxiv.org/pdf/{arxiv_id}")
        print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help"}:
        print(__doc__)
        sys.exit(0)
    
    query = None
    author = None
    category = None
    ids = None
    max_results = None
    metadata = False
    sort = "relevance"
    
    i = 0
    positional = []
    while i < len(args):
        if args[i] == "--metadata":
            metadata = True
            i += 1
        elif args[i] == "--max" and i + 1 < len(args):
            max_results = int(args[i + 1]); i += 2
        elif args[i] == "--sort" and i + 1 < len(args):
            sort = args[i + 1]; i += 2
        elif args[i] == "--author" and i + 1 < len(args):
            author = args[i + 1]; i += 2
        elif args[i] == "--category" and i + 1 < len(args):
            category = args[i + 1]; i += 2
        elif args[i] == "--id" and i + 1 < len(args):
            ids = args[i + 1]; i += 2
        else:
            positional.append(args[i]); i += 1
    
    if positional:
        query = " ".join(positional)
    
    search(query=query, author=author, category=category, ids=ids, max_results=max_results, sort=sort, metadata=metadata)
