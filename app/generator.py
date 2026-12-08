"""Answer generation: retrieved chunks + question -> grounded answer with citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import anthropic

from app.config import Settings
from app.store import RetrievedChunk

SYSTEM_PROMPT = """You are a customer support assistant for Northstar Bank, a digital bank.

Answer the customer's question using ONLY the help-centre excerpts provided in <sources>.

Rules:
- If the sources do not contain the answer, say you don't have that information and suggest
  contacting support through in-app chat. Do not guess, and do not use outside knowledge about
  other banks.
- Cite every factual sentence with the source id in square brackets, e.g. [card-freeze-lost-card].
  Only cite ids that appear in <sources>.
- Keep answers short: 2 to 5 sentences, or a short numbered list for step-by-step instructions.
- Never ask the customer for their full card number, PIN, CVV, passwords or one-time codes.
- If the customer describes possible fraud or a lost card, tell them to freeze the card first."""

REFUSAL_MESSAGE = (
    "Sorry, I can't help with that here. Please contact support through in-app chat."
)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    model: str = ""
    refused: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


def format_sources(chunks: list[RetrievedChunk]) -> str:
    blocks = [
        f'<source id="{c.doc_id}" section="{c.section}">\n{c.text}\n</source>' for c in chunks
    ]
    return "<sources>\n" + "\n".join(blocks) + "\n</sources>"


def extract_citations(text: str, allowed: set[str]) -> list[str]:
    found = re.findall(r"\[([a-z0-9][a-z0-9\-]*)\]", text)
    # Keep order, drop duplicates, drop anything the model invented.
    return [c for c in dict.fromkeys(found) if c in allowed]


class Generator:
    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None):
        self.settings = settings
        # Zero-arg client picks up ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        user_content = f"{format_sources(chunks)}\n\nCustomer question: {question}"
        response = self.client.beta.messages.create(
            model=self.settings.llm_model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
            output_config={"effort": self.settings.llm_effort},
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        usage = (response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            return Answer(REFUSAL_MESSAGE, model=response.model, refused=True,
                          input_tokens=usage[0], output_tokens=usage[1])

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return Answer(
            text=text,
            citations=extract_citations(text, {c.doc_id for c in chunks}),
            model=response.model,
            input_tokens=usage[0],
            output_tokens=usage[1],
        )
