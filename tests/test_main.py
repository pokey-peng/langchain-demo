from pathlib import Path
import sys
from collections.abc import Iterator, Sequence
from unittest.mock import patch

import pytest
from pytest import CaptureFixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import build_llm, format_response_content, get_api_key_from_env, main, prompt_non_empty, should_exit


class FakeResponse:
    content: object

    def __init__(self, content: object) -> None:
        self.content = content

    @property
    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return str(self.content)


class FakeChunk:
    text: str

    def __init__(self, text: str) -> None:
        self.text = text


class FakeLLM:
    _stream_responses: list[list[FakeChunk]]
    invocations: list[list[object]]

    def __init__(self, responses: Sequence[Sequence[FakeChunk]]) -> None:
        self._stream_responses = [list(response) for response in responses]
        self.invocations = []

    def stream(self, messages: list[object]) -> Iterator[FakeChunk]:
        self.invocations.append(list(messages))
        yield from self._stream_responses.pop(0)


def test_format_response_content_with_string() -> None:
    assert format_response_content("hello") == "hello"


def test_format_response_content_with_non_string() -> None:
    assert format_response_content([{"text": "hello"}]) == "[{'text': 'hello'}]"


def test_format_response_content_with_none() -> None:
    assert format_response_content(None) == ""


def test_build_llm_configuration() -> None:
    llm = build_llm("test-key")
    assert llm.model_name == "glm-5"
    assert str(llm.openai_api_base) == "https://open.bigmodel.cn/api/paas/v4/"


def test_prompt_non_empty_rejects_blank_input() -> None:
    with patch("builtins.input", return_value="   "), pytest.raises(SystemExit):
        _ = prompt_non_empty("请输入你的问题: ")


def test_get_api_key_from_env_prefers_non_empty_values() -> None:
    with patch.dict("os.environ", {"GLM_API_KEY": "  env-key  ", "ZHIPUAI_API_KEY": "other-key"}, clear=True):
        assert get_api_key_from_env() == "env-key"


def test_should_exit_accepts_common_exit_commands() -> None:
    assert should_exit("exit") is True
    assert should_exit("退出") is True
    assert should_exit("继续") is False


def test_main_runs_with_mocked_model(capsys: CaptureFixture[str]) -> None:
    fake_llm = FakeLLM([[FakeChunk("mocked "), FakeChunk("answer")]])

    with (
        patch("main.getpass", return_value="test-key"),
        patch("builtins.input", side_effect=["你好", "退出"]),
        patch("main.build_llm") as mock_build_llm,
    ):
        mock_build_llm.return_value = fake_llm

        main()

    captured = capsys.readouterr()
    assert "输入问题开始对话" in captured.out
    assert "GLM5 回复" in captured.out
    assert "mocked answer" in captured.out
    assert "会话已结束。" in captured.out
    assert len(fake_llm.invocations) == 1


def test_main_uses_env_api_key_without_prompting(capsys: CaptureFixture[str]) -> None:
    fake_llm = FakeLLM([[FakeChunk("env "), FakeChunk("answer")]])

    with (
        patch.dict("os.environ", {"GLM_API_KEY": "env-key"}, clear=True),
        patch("main.getpass") as mock_getpass,
        patch("builtins.input", side_effect=["你好", "退出"]),
        patch("main.build_llm") as mock_build_llm,
    ):
        mock_build_llm.return_value = fake_llm

        main()

    captured = capsys.readouterr()
    mock_getpass.assert_not_called()
    mock_build_llm.assert_called_once_with("env-key")
    assert "env answer" in captured.out


def test_main_keeps_conversation_history_between_turns() -> None:
    fake_llm = FakeLLM([
        [FakeChunk("第一轮"), FakeChunk("回复")],
        [FakeChunk("第二轮"), FakeChunk("回复")],
    ])

    with (
        patch("main.getpass", return_value="test-key"),
        patch("builtins.input", side_effect=["你好", "继续聊", "退出"]),
        patch("main.build_llm", return_value=fake_llm),
    ):
        main()

    assert len(fake_llm.invocations) == 2
    assert len(fake_llm.invocations[0]) == 2
    assert len(fake_llm.invocations[1]) == 4


def test_main_streams_output_immediately(capsys: CaptureFixture[str]) -> None:
    fake_llm = FakeLLM([[FakeChunk("流式"), FakeChunk("输出")]])

    with (
        patch("main.getpass", return_value="test-key"),
        patch("builtins.input", side_effect=["你好", "退出"]),
        patch("main.build_llm", return_value=fake_llm),
    ):
        main()

    captured = capsys.readouterr()
    assert "流式输出\n\n会话已结束。" in captured.out
