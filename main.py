import os
from getpass import getpass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import APIError, APIStatusError
from pydantic import SecretStr


SYSTEM_PROMPT = "你是一个简洁、准确的中文 AI 助手。"
GLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
GLM_MODEL = "glm-5"
API_KEY_ENV_VARS = ("GLM_API_KEY", "ZHIPUAI_API_KEY")
EXIT_COMMANDS = {"exit", "quit", "q", "退出"}


def build_llm(api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=GLM_MODEL,
        api_key=SecretStr(api_key),
        base_url=GLM_BASE_URL,
        temperature=0.2,
    )


def format_response_content(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return str(content)


def get_api_key_from_env() -> str | None:
    for env_var in API_KEY_ENV_VARS:
        value = os.getenv(env_var, "").strip()
        if value:
            return value
    return None


def prompt_non_empty(prompt_text: str, secret: bool = False) -> str:
    try:
        value = getpass(prompt_text) if secret else input(prompt_text)
    except (EOFError, KeyboardInterrupt) as exc:
        raise SystemExit("输入已取消。") from exc

    normalized_value = value.strip()
    if not normalized_value:
        raise SystemExit("输入不能为空。")
    return normalized_value


def resolve_api_key() -> str:
    api_key = get_api_key_from_env()
    if api_key is not None:
        return api_key
    return prompt_non_empty("请输入你的 GLM API Key: ", secret=True)


def get_message_text(message: object) -> str:
    text: object = getattr(message, "text", None)
    if text is not None:
        return format_response_content(text)
    content: object = getattr(message, "content", None)
    return format_response_content(content)


def stream_with_error_handling(llm: ChatOpenAI, messages: list[SystemMessage | HumanMessage | AIMessage]) -> str:
    response_parts: list[str] = []

    try:
        print("\nGLM5 回复：\n")
        for chunk in llm.stream(messages):
            chunk_text = get_message_text(chunk)
            if not chunk_text:
                continue
            print(chunk_text, end="", flush=True)
            response_parts.append(chunk_text)
        print()
    except APIStatusError as exc:
        raise SystemExit(f"GLM API 请求失败: {exc.status_code} {exc.message}") from exc
    except APIError as exc:
        raise SystemExit(f"GLM API 调用失败: {exc}") from exc

    return "".join(response_parts)


def should_exit(user_input: str) -> bool:
    normalized_value = user_input.strip()
    return normalized_value in EXIT_COMMANDS or normalized_value.lower() in EXIT_COMMANDS


def run_chat_session(llm: ChatOpenAI) -> None:
    messages: list[SystemMessage | HumanMessage | AIMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
    print("输入问题开始对话，输入 exit、quit、q 或 退出 结束。")

    while True:
        user_input = prompt_non_empty("你： ")
        if should_exit(user_input):
            print("\n会话已结束。")
            return

        messages.append(HumanMessage(content=user_input))
        response_text = stream_with_error_handling(llm, messages)
        messages.append(AIMessage(content=response_text))


def main() -> None:
    api_key = resolve_api_key()
    llm = build_llm(api_key)
    run_chat_session(llm)


if __name__ == "__main__":
    main()
