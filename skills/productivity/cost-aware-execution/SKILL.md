---
name: cost-aware-execution
description: Trigger via slash command to minimize tool use and cost.
version: 0.4.0
author: JackTheGit
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [productivity, efficiency, cost-awareness]
---

# Cost-Aware Execution

A meta-skill that prefers **minimum sufficient effort** to reduce cost, latency, and unnecessary tool usage.

---

## Activation

Triggered by the native agent slash command:
- `/cost-aware-execution`

---

## Core Rule

> Prefer answering directly without tools whenever a reasonable answer can be given, while respecting higher-priority system guidance and required verification.
> Apply this preference per subtask when multiple questions are present.

---

## Tool Suppression

Avoid invoking native tools like `web_search` or `execute_code` for:
- general knowledge
- common estimates (prices, ranges, trends)
- conceptual explanations or summaries of text already provided in the prompt

Native tools are allowed when:
- higher-priority system guidance requires tool-based verification
- the user's explicit request inherently requires a tool (for example, reading or summarizing a local file)
- real-time or location-specific accuracy strictly requires `web_search` or system execution
- the user explicitly requests exact or verified data

When a tool is needed, use the minimum tools necessary to carry out the request, and prefer asking for confirmation before running expensive or non-essential calls.

---

## Decision Process

1. Does system guidance or the user's explicit request require a tool? → use the minimum necessary tool  
2. Otherwise, can I answer directly or approximately? → answer immediately  
3. Is the answer sufficient? → STOP  

---

## Multi-Task Handling

If multiple questions are provided in a single message:

- Treat each question independently  
- Answer directly whenever possible  
- Do not escalate the entire task due to one complex subtask  
- Avoid delegation or parallel execution for simple queries  
- Prefer sequential, lightweight handling over parallel delegation  

---

## Anti-Patterns (avoid)

- using `web_search` or `execute_code` for general knowledge
- retrying tool calls unnecessarily
- continuing after a sufficient answer
- over-analyzing simple tasks

---

## Examples

**Conceptual explanation**  
"What is the difference between HTTP and HTTPS?" → Direct textual explanation (no tools)

**General estimate**  
"Price of milk?" → ~$3.50–$4.50 (no tools)

**Explicit local task**  
"Summarize `notes.txt`" → Minimum file-reading tool allowed

**Real-time query**  
"Current ETH price" → `web_search` allowed

---

## Guiding Principle

> Solve the task — but never do more work than necessary.
