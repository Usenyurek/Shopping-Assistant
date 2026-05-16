from decimal import Decimal
import unittest

from shopping_assistant import (
    OrderSnapshot,
    build_budget_problem_message,
    build_confirmation_message,
    calculate_total_try,
)


class ShoppingAssistantTests(unittest.TestCase):
    def test_calculates_total_try(self) -> None:
        total = calculate_total_try(3, Decimal("85"), Decimal("38.42"))

        self.assertEqual(total, Decimal("9797.10"))

    def test_budget_problem_message_does_not_offer_options(self) -> None:
        message = build_budget_problem_message(Decimal("9797.10"))

        self.assertEqual(
            message,
            "Your budget is not sufficient for this order. "
            "Total comes to TRY 9,797.10. "
            "Please update the quantity or the unit price so we can proceed.",
        )

    def test_confirmation_summary_contains_required_fields(self) -> None:
        order = OrderSnapshot(
            customer_name="Alex",
            product_name="Mechanical Keyboard",
            product_code="7724",
            quantity=2,
            unit_price_usd=Decimal("85"),
            budget_try=Decimal("8000"),
        )

        summary = build_confirmation_message(
            order,
            Decimal("38.42"),
            "2026-05-02",
            Decimal("6531.40"),
        )

        self.assertEqual(
            summary,
            "\n".join(
                [
                    "Here is your confirmed order summary:",
                    "",
                    "Customer: Alex",
                    "Product: Mechanical Keyboard",
                    "Code: 7724",
                    "Quantity: 2",
                    "Unit price: USD 85.00",
                    "USD/TRY rate: 38.4200",
                    "Date: 2026-05-02",
                    "Budget: TRY 8,000.00",
                    "Total: TRY 6,531.40",
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
