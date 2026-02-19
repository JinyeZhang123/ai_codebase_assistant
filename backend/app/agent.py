import operator
import asyncio
from typing import TypedDict, Annotated, Sequence, List
from functools import partial

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from app.retrieve import search_code
from app.settings import DEFAULT_LLM_MODEL

# 1. 定义状态 (State)
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    context: str
    docs: List[dict]  # 新增：存储原始文档信息，方便前端展示

# 2. 定义节点 (Nodes)

async def retrieve_node(state: AgentState):
    """
    检索节点：分析用户最后的消息，执行代码检索，并将结果存入 context。
    这是 "检索 (Retrieve)" 阶段。
    """
    last_message = state["messages"][-1]
    query = last_message.content
    
    # 将同步的 search_code 放入线程池执行，避免阻塞 async loop
    loop = asyncio.get_running_loop()
    # 使用 partial 绑定参数
    search_func = partial(search_code, query=query, top_k=5)
    docs = await loop.run_in_executor(None, search_func)
    
    # 格式化上下文，保留引用信息
    context_blocks = []
    for i, d in enumerate(docs, 1):
        context_blocks.append(
            f"[Source {i}]: {d['path']} (L{d['start_line']}-{d['end_line']})\n{d['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)
    
    # 也可以选择把 context 作为 SystemMessage 插入到 messages 里，或者单独存
    return {"context": context, "docs": docs}


async def generate_node(state: AgentState):
    """
    生成节点：基于检索到的上下文，回答用户问题。
    这是 "阅读 (Read) -> 总结 (Summarize)" 阶段。
    """
    llm = ChatOpenAI(model=DEFAULT_LLM_MODEL, temperature=0)
    
    messages = state["messages"]
    context = state.get("context", "")
    
    # 构建 Prompt，包含上下文
    system_prompt = (
        "You are a senior software engineer assistant.\n"
        "You will be provided with code snippets from a repository.\n"
        "Answer the user's question based ONLY on the provided context.\n"
        "You MUST cite sources using [Source X] format.\n"
        "If the context doesn't contain the answer, say you don't know.\n\n"
        f"Context:\n{context}"
    )
    
    # 替换或插入 SystemMessage
    # 简单起见，我们构造一个新的 messages 列表给 LLM
    prompt_messages = [SystemMessage(content=system_prompt)] + list(messages)
    
    response = await llm.ainvoke(prompt_messages)
    return {"messages": [response]}

# 3. 构建图 (Graph)
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

# 定义边 (Edges)
# 逻辑：开始 -> 检索 -> 生成 -> 结束
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# 编译图
app_graph = workflow.compile()
