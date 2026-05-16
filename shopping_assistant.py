from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
EXCHANGE_RATE_URL = "https://open.er-api.com/v6/latest/USD"
DEFAULT_MODEL = "llama3:latest"


SYSTEM_PROMPT = """
You are an LLM-based agentic shopping assistant.

On every turn, inspect the full conversation history and derive the current
shopping transaction state from that history. Do not follow a fixed question
sequence. Decide what to ask from the missing or invalid information present in
the conversation.

Collect exactly these user-provided fields:
- customer_name
- product_name
- product_code
- quantity
- unit_price_usd
- budget_try

Never ask for transaction_date or usd_try_rate. The application fetches the
transaction date from the system clock and the USD/TRY exchange rate from the
internet.

Validation is your responsibility:
- product_code must be exactly 4 digits.
- digits after phrases such as "product code", "code", or "item code" are the
  product_code; 7724 is valid and must be returned as the string "7724".
- quantity must not exceed 5.
- reject invalid product_code or quantity values, leave that field null, and ask
  the user to provide an updated value.

The budget is the user's total TRY budget, like a credit card limit.

Parse multiple fields from a single user message when they are present. When a
later user message corrects an earlier value, use the later value and keep other
valid values from the conversation.

Extraction example:
If the user says "Hi, I'm Alex. I want to buy a mechanical keyboard, product code
7724, 3 units at $85 each.", extract customer_name as Alex, product_name as
mechanical keyboard, product_code as 7724, quantity as 3, and unit_price_usd as
85. Then ask only for budget_try.

If all user-provided fields are present and valid, set ready_for_budget_check to
true and assistant_message to an empty string.

If any user-provided field is missing or invalid, set ready_for_budget_check to
false and put the next natural-language question or rejection in
assistant_message. Ask only for missing or invalid information.

Do not suggest budget fixes, calculate budget options, or decide changes for the
user.

Return JSON only.
""".strip()


TURN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "customer_name",
        "product_name",
        "product_code",
        "quantity",
        "unit_price_usd",
        "budget_try",
        "ready_for_budget_check",
        "assistant_message",
    ],
    "properties": {
        "customer_name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "product_name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "product_code": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "quantity": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "unit_price_usd": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "budget_try": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "ready_for_budget_check": {"type": "boolean"},
        "assistant_message": {"type": "string"},
    },
}


@dataclass(frozen=True)
class OrderSnapshot:
    customer_name: str
    product_name: str
    product_code: str
    quantity: int
    unit_price_usd: Decimal
    budget_try: Decimal


class OllamaChatClient:
    def __init__(self, model: str, chat_url: str) -> None:
        self.model = model
        self.chat_url = chat_url

    def complete_turn(self, history: list[dict[str, str]]) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *history],
            "stream": False,
            "format": TURN_SCHEMA,
            "options": {"temperature": 0},
        }

        request = Request(
            self.chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urlopen(request, timeout=60) as response:
            response_payload = json.loads(response.read().decode("utf-8"))

        return json.loads(extract_ollama_message(response_payload))


class ExchangeRateClient:
    def fetch_usd_try(self) -> Decimal:
        request = Request(EXCHANGE_RATE_URL, headers={"Accept": "application/json"})
        with urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))

        try:
            return Decimal(str(payload["rates"]["TRY"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("USD/TRY rate was not present in the exchange response.") from exc


class ShoppingAssistant:
    def __init__(
        self,
        llm_client: OllamaChatClient,
        exchange_client: ExchangeRateClient,
    ) -> None:
        self.llm_client = llm_client
        self.exchange_client = exchange_client
        self.history: list[dict[str, str]] = []

    def run(self) -> int:
        self.handle_model_turn()

        while True:
            try:
                user_message = input("You: ").strip()
            except EOFError:
                return 0

            if not user_message:
                continue

            self.history.append({"role": "user", "content": user_message})

            if self.handle_model_turn():
                return 0

    def handle_model_turn(self) -> bool:
        turn = self.llm_client.complete_turn(self.history)

        if not turn["ready_for_budget_check"]:
            self.say(turn["assistant_message"])
            return False

        order = order_from_turn(turn)
        transaction_date = date.today().isoformat()
        usd_try_rate = self.exchange_client.fetch_usd_try()
        total_try = calculate_total_try(
            order.quantity,
            order.unit_price_usd,
            usd_try_rate,
        )

        if total_try > order.budget_try:
            message = build_budget_problem_message(total_try)
            self.say(message)
            return False

        self.say(build_confirmation_message(order, usd_try_rate, transaction_date, total_try))
        return True

    def say(self, message: str) -> None:
        print(f"AI: {message}")
        self.history.append({"role": "assistant", "content": message})


def extract_ollama_message(response_payload: dict[str, Any]) -> str:
    try:
        message = response_payload["message"]["content"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("The LLM response did not contain message content.") from exc

    if not isinstance(message, str):
        raise RuntimeError("The LLM response message was not text.")

    return message


def order_from_turn(turn: dict[str, Any]) -> OrderSnapshot:
    return OrderSnapshot(
        customer_name=str(turn["customer_name"]),
        product_name=str(turn["product_name"]),
        product_code=str(turn["product_code"]),
        quantity=int(turn["quantity"]),
        unit_price_usd=Decimal(str(turn["unit_price_usd"])),
        budget_try=Decimal(str(turn["budget_try"])),
    )


def calculate_total_try(
    quantity: int,
    unit_price_usd: Decimal,
    usd_try_rate: Decimal,
) -> Decimal:
    total = Decimal(quantity) * unit_price_usd * usd_try_rate
    return money(total)


def money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def format_money(value: Decimal, currency: str) -> str:
    return f"{currency} {value:,.2f}"


def format_rate(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP):,}"


def build_budget_problem_message(total_try: Decimal) -> str:
    return (
        "Your budget is not sufficient for this order. "
        f"Total comes to {format_money(total_try, 'TRY')}. "
        "Please update the quantity or the unit price so we can proceed."
    )


def build_confirmation_message(
    order: OrderSnapshot,
    usd_try_rate: Decimal,
    transaction_date: str,
    total_try: Decimal,
) -> str:
    return "\n".join(
        [
            "Here is your confirmed order summary:",
            "",
            f"Customer: {order.customer_name}",
            f"Product: {order.product_name}",
            f"Code: {order.product_code}",
            f"Quantity: {order.quantity}",
            f"Unit price: {format_money(order.unit_price_usd, 'USD')}",
            f"USD/TRY rate: {format_rate(usd_try_rate)}",
            f"Date: {transaction_date}",
            f"Budget: {format_money(order.budget_try, 'TRY')}",
            f"Total: {format_money(total_try, 'TRY')}",
        ]
    )


def main() -> int:
    model = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
    chat_url = os.getenv("OLLAMA_CHAT_URL", OLLAMA_CHAT_URL)
    assistant = ShoppingAssistant(
        llm_client=OllamaChatClient(model=model, chat_url=chat_url),
        exchange_client=ExchangeRateClient(),
    )

    try:
        return assistant.run()
    except (HTTPError, URLError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
