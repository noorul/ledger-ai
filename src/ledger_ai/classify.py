"""Ask a model to categorise the items the history rules left uncategorised.

The model only sees those items, and may only answer with an account from a
catalog built from the journal: accounts in the shop-receipt parts of the tree
that were used recently, most used first, with example notes. Recency matters:
journals keep old near-duplicates (Expenses:Food:Snacks next to
Expenses:Food:Grocery:Snacks) and without usage counts a model picks the old
ones. The JSON schema's enum makes any other answer impossible, and every
choice is marked "model guess" in the entry so it can be reviewed.
"""

import json
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, timedelta

from ledger_ai.entry import NAME_MATCH_PREFIXES, UNCATEGORIZED, Draft, History

RECENT_DAYS = 550  # about 18 months
MAX_EXAMPLES = 3
MODEL_GUESS = "model guess"

# (prompt, JSON schema) -> the model's reply text
AskModel = Callable[[str, dict], Awaitable[str]]


@dataclass
class CatalogEntry:
    account: str
    uses: int
    examples: list[str]


def account_catalog(history: History, today: date, days: int = RECENT_DAYS) -> list[CatalogEntry]:
    """Declared shop-receipt accounts used since `today - days`, most used first, with recent example notes."""
    since = today - timedelta(days=days)
    uses = Counter(
        p.account
        for t in history.transactions
        if since <= t.date
        for p in t.postings
        if p.amount is not None and p.account.startswith(NAME_MATCH_PREFIXES) and p.account in history.declared
    )
    examples: dict[str, list[str]] = defaultdict(list)
    for t in reversed(history.transactions):  # newest first
        for p in t.postings:
            seen = examples[p.account]
            if p.note and p.account in uses and len(seen) < MAX_EXAMPLES and p.note not in seen:
                seen.append(p.note)
    return [CatalogEntry(account, n, examples[account]) for account, n in uses.most_common()]


def build_prompt(items: list[str], catalog: list[CatalogEntry]) -> str:
    def describe(entry: CatalogEntry) -> str:
        examples = f"; e.g. {'; '.join(entry.examples)}" if entry.examples else ""
        return f"- {entry.account}  (used {entry.uses} times{examples})"

    accounts = "\n".join([*(describe(e) for e in catalog), f"- {UNCATEGORIZED}"])
    numbered = "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))
    return (
        "You categorise shop purchases for a personal ledger.\n\n"
        "For each item below, choose the account it belongs to from the list. Use the examples to see "
        "what each account is used for in this ledger; accounts are listed most-used first. "
        f"If no account clearly fits, choose {UNCATEGORIZED}.\n\n"
        f"Accounts:\n{accounts}\n\nItems:\n{numbered}"
    )


def choice_schema(catalog: list[CatalogEntry]) -> dict:
    return {
        "type": "object",
        "properties": {
            "choices": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "integer"},
                        "account": {"enum": [e.account for e in catalog] + [UNCATEGORIZED]},
                    },
                    "required": ["item", "account"],
                },
            }
        },
        "required": ["choices"],
    }


async def classify(draft: Draft, history: History, ask: AskModel, today: date) -> list[str]:
    """Categorise the draft's uncategorised items in place. Returns warnings (empty when all went well)."""
    targets = [p for p in draft.postings if p.item and p.account == UNCATEGORIZED]
    catalog = account_catalog(history, today)
    if not targets or not catalog:
        return []
    reply = await ask(build_prompt([p.note for p in targets], catalog), choice_schema(catalog))
    try:
        choices = json.loads(reply)["choices"]
        allowed = {e.account for e in catalog}
        for choice in choices:
            index, account = int(choice["item"]) - 1, choice["account"]
            if 0 <= index < len(targets) and account in allowed:
                targets[index].account, targets[index].reason = account, MODEL_GUESS
    except (ValueError, KeyError, TypeError) as e:
        return [f"the model's categories could not be read ({e!r}); items left uncategorised"]
    return []
