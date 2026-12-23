# ledger-ai

Reads invoices and receipts (PDF or image), extracts line items, and checks
that they add up to the total, as the first step towards adding entries to a
[ledger-cli](https://ledger-cli.org) journal automatically.

```sh
uv run ledger-ai invoice.pdf          # readable summary + reconciliation
uv run ledger-ai --json receipt.jpeg  # extracted invoice as JSON
```

Exit status: 0 reconciles, 1 doesn't, 2 error.

## Backends

- `acp` (default): Claude Code over the Agent Client Protocol via
  `claude-agent-acp`. Uses whatever Claude Code is logged in with, including a
  Claude subscription.
- `openai`: any OpenAI-compatible server with vision, e.g. llama.cpp
  `llama-server` from Unsloth Studio. PDF pages are rendered to images.

```sh
uv run ledger-ai --backend openai --base-url http://127.0.0.1:PORT/v1 \
  --api-key-file ~/.unsloth/studio/auth/llama_api_key_... receipt.jpeg
```

Settings can also come from `LEDGER_AI_BACKEND`, `LEDGER_AI_OPENAI_BASE_URL`,
`LEDGER_AI_OPENAI_MODEL`, `LEDGER_AI_OPENAI_API_KEY_FILE` and
`LEDGER_AI_ACP_AGENT`.

## Evals

Gold data comes from entries already in the journal
(pass `--journal` or set `LEDGER_AI_JOURNAL`).
Cases and run results live in `evals/data/`, which is gitignored because it
holds personal financial data.

```sh
uv run ledger-ai-eval propose ~/Downloads/receipt*.jpeg   # extract + find the journal entry
# review evals/data/cases.jsonl: fix "include", set "status": "confirmed"
uv run ledger-ai-eval refresh                              # re-snapshot expected values
uv run ledger-ai-eval run --backend acp
uv run ledger-ai-eval run --backend openai
uv run ledger-ai-eval compare evals/data/runs/A.json evals/data/runs/B.json
```

A case pairs a receipt with a journal transaction and the postings that came
from that receipt (`include`, indexes into the transaction's postings).
Entries often contain things that aren't on the bill, and payment-side
postings (loyalty points, wallet, card) are not part of the invoice total.
Set `"score_items": false` when the journal's item amounts were derived (e.g.
a total discount spread across items) so only the total is scored.

Scored per case: total within ₹0.01, line-item amounts (multiset match →
precision/recall), exact match (both), and whether the extraction reconciled
on its own.
