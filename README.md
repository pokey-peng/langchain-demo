# LangChain + GLM5 精简示例

这个项目演示如何使用 **LangChain** 调用 **智谱 GLM5**。

特点：

- 使用 `langchain_openai.ChatOpenAI` 走智谱 OpenAI 兼容接口
- 优先从环境变量读取 `API Key`，未提供时再在运行时输入
- 代码尽量精简，适合作为最小示例
- 支持在终端中连续多轮对话
- 终端回复默认使用流式输出，边生成边打印

## 安装依赖

```bash
uv sync
```

## 运行

```bash
uv run python main.py
```

推荐先设置环境变量：

```bash
export GLM_API_KEY="你的 API Key"
```

如果没有设置环境变量，程序会按提示输入 API Key。

启动后可以连续提问，在终端中输入 `exit`、`quit`、`q` 或 `退出` 结束会话。

首次运行时需要：

1. 你的 GLM API Key
2. 你要提问的内容

## 说明

- 模型名使用：`glm-5`
- 接口地址使用：`https://open.bigmodel.cn/api/paas/v4/`
- 如果你的账号侧模型名或接口策略有变动，可以在 `main.py` 中调整 `GLM_MODEL` 或 `GLM_BASE_URL`
