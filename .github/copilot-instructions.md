# Copilot Instructions

## Project Overview

- This repository is a minimal Python CLI demo that calls Zhipu GLM through `langchain_openai.ChatOpenAI`.
- The runtime entrypoint is `main.py`.
- Tests live in `tests/test_main.py` and use mocks instead of real API calls.

## Environment And Commands

- Use Python 3.11 or newer.
- Install dependencies with `uv sync`.
- Run the app with `uv run python main.py`.
- Run tests with `uv run pytest`.
- Run static type checking with `uv run basedpyright`.

## Coding Conventions

- Keep the code small and direct. This repository is intentionally a minimal example.
- Preserve type hints on public functions.
- Keep user-facing prompts and output in Chinese unless the task explicitly requires another language.
- Do not hardcode API keys or other secrets in source files, tests, or documentation.
- Prefer explicit error handling for user input and API failures instead of generic exceptions.

## LLM Integration Notes

- The project targets Zhipu's OpenAI-compatible endpoint, not the default OpenAI base URL.
- Keep `GLM_BASE_URL` and `GLM_MODEL` configurable in `main.py` when changing provider behavior.
- Continue using `pydantic.SecretStr` for API key handling unless there is a strong reason to change it.
- Avoid changes that would force network access in unit tests.

## Testing Expectations

- When changing behavior in `main.py`, update or add tests in `tests/test_main.py`.
- Prefer `pytest` with `unittest.mock.patch` for CLI input, output, and model stubbing.
- Do not write tests that require a real GLM API key or external network connectivity.

## Common Pitfalls

- The CLI is interactive and relies on `input()` and `getpass()`. Non-interactive execution paths should be handled deliberately.
- `format_response_content` should continue to tolerate `None`, strings, and non-string content.
- If LangChain response object handling changes, keep the printed output stable for the CLI and update tests accordingly.

## Useful Reference Files

- `main.py` for runtime flow and provider configuration.
- `tests/test_main.py` for the preferred testing pattern.
- `README.md` for the current setup and run instructions.
