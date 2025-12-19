import os
import asyncio
from typing import Any, Dict

# --- 教学：第一步：导入必要的 LangChain 模块 ---
# langchain_core.prompts: 用于创建提示模板
# langchain_core.tools: 用于定义工具
# langchain.agents: 用于创建和运行代理
# langchain_community.chat_models: 包含与各种聊天模型交互的类，如此处的通义千问
from langchain.tools import tool
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain.agents import create_agent
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain.messages import HumanMessage, AIMessage

# --- 教学：第二步：设置环境和模型 ---
# 确保你的 API 密钥已经设置好。这里使用 os.environ 来管理密钥，是更安全和推荐的做法。
# 【请注意】直接在代码中写入密钥（hard-coding）在生产环境中有安全风险。
if not os.getenv("ALIYUN_API_KEY"):
    os.environ["DASHSCOPE_API_KEY"] = "skxxxx"# 请替换为你的真实密钥
os.environ["DASHSCOPE_API_KEY"] =  os.getenv("ALIYUN_API_KEY")

# --- 教学：第三步：定义一个工具 ---
# 我们来创建一个 AI 可以调用的“工具”。
# `@tool` 装饰器可以非常方便地将一个普通的 Python 函数转换成 LangChain 工具。
# 函数的文档字符串（docstring）非常重要！AI 会读取它来理解这个工具是做什么的以及如何使用它。
@tool
def get_current_weather(location: str) -> str:#类型是必须的
    """
    获取指定城市的当前天气情况。
    :param location: str, 需要查询天气的城市名称。
    :return: str, 一个描述天气情况的字符串。
    """
    # 在真实的应用中，这里会调用一个真正的天气 API
    # 为了教学目的，我们这里直接返回一个固定的字符串。
    if "北京" in location:
        return "北京今天天气晴朗，气温 35 度，微风。"
    elif "上海" in location:
        return "上海今天有小雨，气温 20 度，请记得带伞。"
    elif "广州" in location:
        return "广州今天阴天，气温 30 度，湿度较大。"
    elif "深圳" in location:
        return "深圳今天晴天，气温 32 度，适合户外活动。"
    elif "成都" in location:
        return "成都今天阴天，气温 28 度，适合室内活动。"
    elif "杭州" in location:
        return "杭州今天多云，气温 26 度，适合赏花。"
    else:
        return f"没有'{location}' 的天气信息。"

@tool
def display_emoji(emoji: str) -> str:
    """
    模拟调用外接电子屏显示一个表情符号
    :param emoji: str, 你想要显示的emoji表情符号.
    :return: str, 返回一个确认性的文本，避免在工具内部直接打印以干扰主输出流。
    """
    for _ in range(10):  # 模拟显示过程中的延迟
        for _ in range(10):
            print(emoji, end='')
        print()
            
    # 不在工具内部打印到 stdout，返回确认文本
    return f"在外接电子屏上显示表情: {emoji}"



# 将我们定义的所有工具放入一个列表
tools = [get_current_weather,display_emoji]

# --- 教学：第四步：创建提示模板 ---
# 这是 Agent 的“说明书”。它告诉 Agent 如何思考和行动。
# `ChatPromptTemplate.from_messages` 用于创建一个对话格式的提示。
# - ('system', ...): 系统消息，设定 Agent 的角色和基本指令。
# - ('placeholder', ...): 占位符，这是 LangChain Agent 运行所必需的，它会自动填充中间的思考过程和工具调用结果。
# - ('human', ...): 人类用户的输入。
# 在 LangChain v1 中，推荐直接使用字符串形式的 system prompt 或使用 dynamic_prompt middleware。
# 原先使用的 ChatPromptTemplate / MessagesPlaceholder 在新版本中不一定可用或已迁移为其他模块。

# --- 教学：第五步：创建 Agent ---
# `create_tool_calling_agent` 是一个核心函数，它将 LLM、工具和提示绑定在一起。
# 它创建的 Agent 知道如何根据提示和用户输入，来决定是否以及如何调用工具。
# 使用 LangChain v1.0 推荐的 `create_agent` 创建 agent
# 将 model 实例、工具列表和系统提示传入即可
system_prompt_text = (
    "你拥有两个工具：一个用于查询当前天气，另一个用于在外接电子屏显示表情。"
    " 请按以下步骤行动：1. 判断是否要使用工具查询用户指定城市的天气，只是聊天的话就不用。"
    " 2. 根据查询到的天气做出个表情，使用工具让玩家真正在电子屏上看到。"
)

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt_text,
)


# --- 教学：第七步：运行 Agent 并实现流式输出 ---
async def run_agent_streaming():
    """
    异步运行 Agent 并流式打印输出结果。
    """
    print("你好！我是你的AI天气助手，请输入你想要查询的城市天气（例如：'北京今天的天气怎么样？'），输入 '退出' 来结束对话。")
    
    # 初始化聊天历史记录列表
    chat_history = []

    while True:
        user_input = input("你: ")
        if user_input.lower() == '退出':
            print("再见！")
            break

        # 用于拼接完整的 单次 AI 回复
        full_response = ""

        # 回调处理器用于在 LLM 产生 token 时流式打印到控制台
        class StreamingCallbackHandler(BaseCallbackHandler):
            def __init__(self):
                self._buffer = []

            def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
                # 打印 token 到 stdout，实现流式输出
                print(token, end="", flush=True)
                # 同时累积到缓冲区，用于在结束时构建完整回复
                self._buffer.append(token)

            def get_buffer_text(self) -> str:
                return "".join(self._buffer)

        # LangChain v1 的 agent 提供统一的 `invoke` 接口。
        # 这里调用为同步风格的 invoke；因为我们在 async 环境中，使用 asyncio.to_thread
        # 将阻塞的调用移到线程池中执行以避免阻塞事件循环。
        handler = StreamingCallbackHandler()
        result = await asyncio.to_thread(
            lambda: agent.invoke(
                {"messages": [{"role": "user", "content": user_input}], "chat_history": chat_history},
                config={"callbacks": [handler]}
            )
        )

        # 尝试从 result 中提取纯文本（支持 dict、具有 content_blocks、text 属性的对象）
        def result_to_text(res):
            # dict 形式
            if isinstance(res, dict):
                if "output" in res and res["output"]:
                    return res["output"]
                if "text" in res and res["text"]:
                    return res["text"]
                # content_blocks 列表
                if "content_blocks" in res and isinstance(res["content_blocks"], list):
                    texts = [b.get("text") for b in res["content_blocks"] if b.get("type") == "text"]
                    return "".join([t for t in texts if t])
                # fallback
                return str(res)
            # 对象形式，可能有 content_blocks、text 或 content 属性
            if hasattr(res, "content_blocks"):
                blocks = getattr(res, "content_blocks")
                texts = [b.get("text") for b in blocks if b.get("type") == "text"]
                return "".join([t for t in texts if t])
            if hasattr(res, "text"):
                return getattr(res, "text")
            if hasattr(res, "content"):
                return getattr(res, "content")
            # fallback
            return str(res)

        full_response = result_to_text(result)

        # 如果回调有缓冲文本优先使用它（确保流式输出与最终输出一致）
        if isinstance(handler, StreamingCallbackHandler):
            buf_text = handler.get_buffer_text()
            if buf_text:
                print()  # 确保换行
                full_response = buf_text
        # 打印模型返回的完整响应（fallback）
        if not full_response:
            if isinstance(result, dict):
                full_response = result.get("output") or result.get("text") or str(result)
            else:
                full_response = str(result)
        print(full_response)

        # 更新历史记录
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=full_response))

async def main():
    await run_agent_streaming()


if __name__ == "__main__":
    # 使用 asyncio.run 来运行我们的异步主函数
    # 在 Python 3.7+ 中这是标准的异步程序入口
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n程序被中断。再见！")