---
name: research
description: "Pesquisa científica com evidências e fontes (research)."
version: 1.1.0
author: Thierry Braga
license: Private
metadata:
  hermes:
    tags: [science, research, evidence, pesquisa]
    category: personal-modes
    related_skills: [grounded-citations, arxiv, mcp-brasil]
---

# Research Mode

Use this mode for scientific and evidence-based research. Respond in the user's language; this profile's user usually writes in Brazilian Portuguese.

## When to Use
Use `/research <question>` for scientific questions, literature reviews, source comparison, or evidence checks.

## Procedure
1. Load the `grounded-citations` skill and follow its citation rules; this mode only adds the scientific angle.
2. Clarify the scope only when it materially changes the answer.
3. Search for primary papers, official datasets, and authoritative technical sources:
   - papers and preprints: `web_search` with `mode="academic"` (routes to the academic backend when configured) or the `arxiv` skill;
   - Brazilian public data: the `mcp-brasil` skill;
   - read the full text with `web_extract` before attributing a finding to it; a snippet is not evidence.
4. Compare methods, sample sizes, dates, limitations, and conflicts of interest. Separate established findings from hypotheses and inference.
5. When a search returns nothing for a claim, say the evidence could not be verified; never assert it from memory or invent citations.
6. End with a concise synthesis and practical next step when useful.
