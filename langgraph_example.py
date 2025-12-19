import os
from typing import Literal

# 1. 导入 LangChain 和 LangGraph 的核心组件
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_community.chat_models.tongyi import ChatTongyi

# ======================================================
# 第一步：定义工具 (Tools)
# ======================================================

@tool
def power_calculator(base: int, exponent: int) -> int:
    """计算 base 的 exponent 次方。当你需要处理数学幂运算时请调用我。"""
    return base ** exponent

# ======================================================
# 第二步：初始化模型并绑定工具
# ======================================================

if not os.getenv("ALIYUN_API_KEY"):
    os.environ["DASHSCOPE_API_KEY"] = "skxxxx"# 请替换为你的真实密钥
os.environ["DASHSCOPE_API_KEY"] =  os.getenv("ALIYUN_API_KEY")


# 初始化我们的大语言模型 (LLM)
# 我们选择通义千问的 'qwen-plus' 模型
# streaming=True 是实现流式输出的关键
llm = ChatTongyi(
    model_name="qwen-flash",
    streaming=True,  # 开启流式输出
)

# 让“分析员”具备调用计算器的能力

llm_with_tools = llm.bind_tools([power_calculator])

# ======================================================
# 第三步：定义节点 (Nodes) - 即“办事员”的逻辑
# ======================================================

# 节点 1：数据分析员
def analyst_node(state: MessagesState):
    """
    分析员负责思考：是该算数，还是该把结果传给作家。
    """
    messages = state["messages"]
    system_prompt = SystemMessage(
        content="你是严谨的数据分析员。如果用户问数学问题，请调用工具计算。"
                "如果工具已经给出了结果，请直接说出该数字，不要废话。"
    )
    # 调用绑定了工具的模型
    response = llm_with_tools.invoke([system_prompt] + messages)
    # 返回的消息会自动合并到 state 的 messages 列表中
    return {"messages": [response]}

# 节点 2：文案作家
def writer_node(state: MessagesState):
    """
    作家负责润色：把枯燥的数字变成优美的文字。
    """
    messages = state["messages"]
    system_prompt = SystemMessage(
        content="你是才华横溢的诗人。请根据对话中的数字结果，写一句简短但富有哲理的诗句。"
    )
    # 作家不需要工具，使用原始 llm 即可
    response = llm.invoke([system_prompt] + messages)
    return {"messages": [response]}

# 节点 3：工具执行节点 (使用 LangGraph 官方预置的 ToolNode)
tool_node = ToolNode([power_calculator])

# ======================================================
# 第四步：构建工作流 (Graph) - 定义“交通规则”
# ======================================================

# 1. 定义路由逻辑：决定分析员做完事后去哪
def should_continue(state: MessagesState) -> Literal["tools", "writer"]:
    last_message = state["messages"][-1]
    # 如果模型产生了工具调用指令，则去 "tools" 节点
    if last_message.tool_calls:
        return "tools"
    # 否则，说明计算完成，去 "writer" 节点润色
    return "writer"

# 2. 创建状态图
workflow = StateGraph(MessagesState)

# 3. 添加节点到图中
workflow.add_node("analyst", analyst_node)
workflow.add_node("writer", writer_node)
workflow.add_node("tools", tool_node)

# 4. 设置连接边
workflow.add_edge(START, "analyst")          # 起点 -> 分析员

# 分析员后的分支判断
workflow.add_conditional_edges(
    "analyst",
    should_continue,
)

workflow.add_edge("tools", "analyst")       # 工具执行完 -> 回到分析员（让它看结果）
workflow.add_edge("writer", END)            # 作家写完 -> 终点

# 5. 编译
app = workflow.compile()

# ======================================================
# 第五步：运行并展示结果
# ======================================================

if __name__ == "__main__":
    print("--- 欢迎来到数字趣闻编辑部 ---")
    query = "请帮我计算 2 的 10 次方是多少，并为此写句诗。"
    
    # 使用 stream 模式运行，可以看到每一步的流转
    inputs = {"messages": [HumanMessage(content=query)]}
    
    for event in app.stream(inputs, stream_mode="values"):
        if "messages" in event:
            last_msg = event["messages"][-1]
            
            # 简单的美化输出
            role = last_msg.__class__.__name__
            content = last_msg.content
            
            if role == "HumanMessage":
                print(f"\n用户: {content}")
            elif role == "AIMessage":
                if last_msg.tool_calls:
                    print(f"\n分析员: (正在计算 {last_msg.tool_calls[0]['args']}...)")
                else:
                    # 这里可能是分析员在汇报结果，也可能是作家在作诗
                    # 我们可以通过内容简单判断，或者在 node 里加标识
                    print(f"\n助手回复: {content}")
            elif role == "ToolMessage":
                print(f"工具结果: {content}")

    print("\n--- 任务完成 ---")
