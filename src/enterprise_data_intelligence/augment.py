"""Paraphrase the ticket templates with the local LLM to add wording variety.

The output is written once to data/raw/ticket_paraphrases.jsonl and committed, so
training and evaluation are reproducible without running the LLM again.
"""

import json

from pydantic import BaseModel, Field

from enterprise_data_intelligence.config import RAW_DIR
from enterprise_data_intelligence.llm import OllamaClient
from enterprise_data_intelligence.synthetic import TEMPLATES

PARAPHRASE_PATH = RAW_DIR / "ticket_paraphrases.jsonl"
PER_TEMPLATE = 10

PROMPT = """Rewrite this employee support ticket {n} different ways.
Keep the same problem and meaning. Vary the vocabulary: use synonyms and different
sentence structure, and avoid repeating the original's key words where possible.
Mix short and longer, casual and formal phrasings. One sentence each.

Ticket: {ticket}"""


class Paraphrases(BaseModel):
    paraphrases: list[str] = Field(min_length=PER_TEMPLATE, max_length=PER_TEMPLATE)


def paraphrase(client: OllamaClient, ticket: str, seed: int) -> list[str]:
    messages = [
        {"role": "user", "content": PROMPT.format(n=PER_TEMPLATE, ticket=ticket)}
    ]
    result = client.structured(messages, Paraphrases, temperature=0.9, seed=seed)
    unique = dict.fromkeys(p.strip() for p in result.paraphrases if p.strip())
    return [p for p in unique if p.lower() != ticket.lower()]


def main() -> None:
    rows = []
    with OllamaClient() as client:
        for department, sentences in TEMPLATES.items():
            for position, ticket in enumerate(sentences):
                seed = len(rows)  # deterministic per run order
                for text in paraphrase(client, ticket, seed):
                    rows.append(
                        {"department": department, "template": position, "text": text}
                    )
                print(f"{department}/{position}: {ticket}")
    with PARAPHRASE_PATH.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"Wrote {len(rows)} paraphrases -> {PARAPHRASE_PATH}")


if __name__ == "__main__":
    main()
