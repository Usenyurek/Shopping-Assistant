# LLM-based Agentic Shopping Assistant

This project is a command-line LLM-based agentic shopping assistant. It completes
a shopping transaction by conversing with the user in natural language.

The assistant does not follow a fixed question sequence. On every turn, the full
conversation history is sent to the LLM, and the LLM decides which required
fields are missing or invalid.

## Requirements

- Python 3.10 or newer
- Ollama installed and running locally
- The `llama3` model pulled in Ollama
- Internet connection for the live USD/TRY exchange rate

No OpenAI API key is required.

## Installation

Install Ollama from:

https://ollama.com/download

Then pull the local model:

```powershell
ollama pull llama3
```

If Ollama is not already running, start it:

```powershell
ollama serve
```

## Run

From the project directory:

```powershell
python shopping_assistant.py
```

## Test

Run the unit tests:

```powershell
python -m unittest
```

Expected result:

```text
Ran 3 tests
OK
```

## Example Conversation

```text
AI: Please provide the product name.
You: Hi, I am Alex. I want to buy a mechanical keyboard, product code 7724, 3 units at 85 USD each.
AI: Please provide your budget in TRY.
You: 8000 TRY
AI: Your budget is not sufficient for this order. Total comes to TRY ... Please update the quantity or the unit price so we can proceed.
You: Make it 2 units instead.
AI: Here is your confirmed order summary:

Customer: Alex
Product: mechanical keyboard
Code: 7724
Quantity: 2
Unit price: USD 85.00
USD/TRY rate: ...
Date: ...
Budget: TRY 8,000.00
Total: ...
```

## Implemented Requirements

- The LLM receives the full conversation history on every turn.
- The LLM extracts multiple fields from a single user message.
- The LLM validates the 4-digit product code format.
- The LLM enforces the maximum quantity value of 5.
- The transaction date is fetched from the system clock.
- The USD/TRY exchange rate is fetched live from the internet.
- The Python code calculates the final TRY total after all required fields are valid.
- If the budget is insufficient, the assistant only notifies the user and asks for an updated quantity or unit price.

## Project Files

- `shopping_assistant.py`: main application
- `test_shopping_assistant.py`: unit tests for deterministic calculation and output formatting
- `README.md`: setup and usage instructions

Generated folders such as `__pycache__` are not needed for submission.
