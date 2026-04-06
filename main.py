import logging
import asyncio
import re
import uuid
import time
import json
from datetime import datetime
from operator import add
from typing import List, Optional, TypedDict, Annotated
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.messages import AIMessage, AnyMessage, HumanMessage
# prompt模版
from langchain_core.prompts import ChatPromptTemplate
# langgraph 相关
from langgraph.constants import END
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
# 向量数据库和RAG相关
from langchain_chroma import Chroma
from vectorSave import generate_vectors, MyVectorDBConnector
# openai的向量模型
from langchain_openai import OpenAIEmbeddings
# MCP 服务相关
from langchain_mcp_adapters.client import MultiServerMCPClient
# 部署REST API相关
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn
# 引入
from env_utils import ONEAPI_API_BASE, ONEAPI_API_KEY, ONEAPI_CHAT_MODEL, ONEAPI_EMBEDDING_MODEL

# 设置日志模版
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename=f"runtime/logs/app-{datetime.now().date()}.log",
    filemode='a',
    encoding='utf-8'
)
logger = logging.getLogger(__name__)

# 向量数据库chromaDB设置相关
CHROMADB_DIRECTORY = "chromaDB"  # chromaDB向量数据库的持久化路径
CHROMADB_COLLECTION_NAME = "diagnosis"  # 待查询的chromaDB向量数据库的集合名称

llm = ChatOpenAI(
    base_url=ONEAPI_API_BASE,
    api_key=ONEAPI_API_KEY,
    model=ONEAPI_CHAT_MODEL
)

# 申明全局变量 全局调用
model = None  # 使用的LLM模型
embeddings = None  # 使用的Embedding模型
vectorstore = None  # 向量数据库实例
prompt = None  # prompt内容
graph = None  # 状态图

# API服务设置相关  根据自己的实际情况进行调整
PORT = 8012  # 服务访问的端口
GRAPH_NODES = ("guidance", "diagnosis", "doctor", "error")

# 定义State
class State(TypedDict):
    # messages: Annotated[list[str], add]
    messages: list[AnyMessage]
    type: str

# 定义Message类
class Message(BaseModel):
    role: str
    content: str

# 定义ChatCompletionRequest类
class ChatCompletionRequest(BaseModel):
    messages: List[Message]
    stream: Optional[bool] = False

# 定义ChatCompletionResponseChoice类
class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Optional[str] = None

# 定义ChatCompletionResponse类
class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    choices: List[ChatCompletionResponseChoice]
    system_fingerprint: Optional[str] = None

# 格式化响应，对输入的文本进行段落分隔、添加适当的换行符，以及在代码块中增加标记，以便生成更具可读性的输出
def format_response(response):
    # 使用正则表达式 \n{2, }将输入的response按照两个或更多的连续换行符进行分割。这样可以将文本分割成多个段落，每个段落由连续的非空行组成
    paragraphs = re.split(r'\n{2,}', response)
    # 空列表，用于存储格式化后的段落
    formatted_paragraphs = []
    # 遍历每个段落进行处理
    for para in paragraphs:
        # 检查段落中是否包含代码块标记
        if '```' in para:
            # 将段落按照```分割成多个部分，代码块和普通文本交替出现
            parts = para.split('```')
            for i, part in enumerate(parts):
                # 检查当前部分的索引是否为奇数，奇数部分代表代码块
                if i % 2 == 1:  # 这是代码块
                    # 将代码块部分用换行符和```包围，并去除多余的空白字符
                    parts[i] = f"\n```\n{part.strip()}\n```\n"
            # 将分割后的部分重新组合成一个字符串
            para = ''.join(parts)
        else:
            # 否则，将句子中的句点后面的空格替换为换行符，以便句子之间有明确的分隔
            para = para.replace('. ', '.\n')
        # 将格式化后的段落添加到formatted_paragraphs列表
        # strip()方法用于移除字符串开头和结尾的空白字符（包括空格、制表符 \t、换行符 \n等）
        formatted_paragraphs.append(para.strip())
    # 将所有格式化后的段落用两个换行符连接起来，以形成一个具有清晰段落分隔的文本
    return '\n\n'.join(formatted_paragraphs)

def supervisor_node(state: State):
    logger.info(">>> supervisor_node <<<")
    writer = get_stream_writer()
    writer({"node":">>>> supervisor_node  <<<"})
    # 根据用户的问题，对问题进行分类。分类结果保存到type当中
    prompt = """你是一个专业的客服助手，负责对用户的问题进行分类，并将任务分给其他Agent执行。
                如果用户的问题是和病人的就诊记录相关的，那就返回 guidance。
                如果用户的问题是和病情诊断与治疗相关的，那就返回 diagnosis。
                如果用户的问题是和医生信息相关的，那就返回 doctor。
                其他的问题，返回 error。
                除了这几个选项外，不要返回任何其他的内容。
                """
    prompts =[
        {"role":"system","content":prompt},
        {"role":"user","content":state["messages"][0]}
    ]

    if state.get("type") in GRAPH_NODES:
        #writer({"supervisor_step":f"已获得{state['type']} 智能体处理结果"})
        return {"type": END}
    else:
        response = llm.invoke(prompts)
        logger.info(f"Supervisor response: {response}")
        typeRes = response.content
        #writer({"supervisor_step":f"问题分类结果:{typeRes}"})

        if typeRes in GRAPH_NODES:
            return {"type":typeRes}
        else:
            raise ValueError(f"type is not in {GRAPH_NODES}")
        

async def guidance_node(state:State):
    logger.info(">>> guidance_node <<<")
    writer = get_stream_writer()
    writer({"node":">>> guidance_node  <<<"})

    system_prompt ="你是一个专业的导诊护士，需要根据病人编号，获取病人的就诊记录。并将就诊记录按时间进行倒序排列。整理出前三次"

    prompts = [
        {"role":"system","content":system_prompt},
        {"role":"user","content":state["messages"][0]}
    ]

    client = MultiServerMCPClient(
        {
            "guidanceServer":{
                "url":"http://localhost:8000/sse",
                "transport":"sse",
            }
        }
    )

    tools = await client.get_tools()
    agent = create_agent(
        model=llm,
        tools=tools
    )
    response = await agent.ainvoke({"messages":prompts})
    # writer({"guidance_result":response["messages"][-1].content})
    return {"messages":[AIMessage(content = response["messages"][-1].content)], "type":"guidance"}

def doctor_node(state:State):
    logger.info(">>> doctor_node <<<")
    writer = get_stream_writer()
    writer({"node":">>> doctor_node  <<<"})
    system_prompt ="你是一个经验丰富的医生，根据用户的问题，给出不超过100个字的医生介绍。"
    
    prompts=[
        {"role":"system","content":system_prompt},
        {"role":"user","content":state["messages"][0]}
    ]
    response = llm.invoke(prompts)
    # writer({"doctor_result":response.content})
    return {"messages":[AIMessage(content = response.content)], "type":"doctor"}

def diagnosis_node(state: State):
    logger.info(">>> diagnosis_node <<<")
    writer = get_stream_writer()
    writer({"node":">>> diagnosis_node <<<"})
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """
            你是一位经验丰富的医生，你的任务是根据下面的参考信息回答用户的问题。
            参考信息:
                {sampLes}
            请用中文回答问题
        """),
        ("user", "{text}")
    ])
    query = state["messages"][0]

    # 搜索向量数据库的相关文档
    samples = []
    vector_db = MyVectorDBConnector(CHROMADB_COLLECTION_NAME, generate_vectors)
    search_results = vector_db.search(query, 10)
    logger.info(f"documents result: {search_results['documents']}")

    # 将成功搜索出来的文档传入提示词模版
    for doc in search_results['documents']:
        samples.append(doc)
    prompt = prompt_template.invoke({"sampLes": samples, "text": query})

    # 根据文档信息，调用大模型进行回答
    response = llm.invoke(prompt)
    # writer({"diagnosis_result":response.content})
    # print({"diagnosis_result":response.content})
    return {"messages": [AIMessage(content=response.content)], "type": "diagnosis"}

def error_node(state: State):
    logger.info(">>> error_node <<<")
    writer = get_stream_writer()
    writer({"node":">>> error_node  <<<"})

    return {"messages":[AIMessage(content = "抱歉，我没有理解你的问题。请重新描述你的问题。")],"type":"error"}

# 条件路由
def routing_func(state: State):
    logger.info(f"routing state :{state}")
    logger.info(f"routing state type :{state["type"]}")
    if state["type"] == "diagnosis":
        return "diagnosis_node"
    elif state["type"] == "doctor":
        return "doctor_node"
    elif state["type"] == "guidance":
        return "guidance_node"
    elif state["type"] == END:
        return END
    else:
        return "error_node"

# 构建图 指定State
builder = StateGraph(State)
# 添加Node
builder.add_node("supervisor_node", supervisor_node)
builder.add_node("guidance_node", guidance_node)
builder.add_node("diagnosis_node", diagnosis_node)
builder.add_node("error_node", error_node)
builder.add_node("doctor_node",doctor_node)

# 添加dge
builder.add_edge(START, "supervisor_node")
builder.add_conditional_edges("supervisor_node", routing_func, ["guidance_node", "diagnosis_node", "error_node", "doctor_node", END])
builder.add_edge("guidance_node", "supervisor_node")
builder.add_edge("diagnosis_node", "supervisor_node")
builder.add_edge("error_node","supervisor_node")
builder.add_edge("doctor_node", "supervisor_node")

# 构建图
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer = checkpointer)


# 定义了一个异步函数 lifespan，它接收一个FastAPI应用实例app作为参数。这个函数将管理应用的生命周期，包括启动和关闭时的操作
# 函数在应用启动时执行一些初始化操作，如设置搜索引擎、加载上下文数据、以及初始化问题生成器
# 函数在应用关闭时执行一些清理操作
# @asynccontextmanager 装饰器用于创建一个异步上下文管理器，它允许你在 yield 之前和之后执行特定的代码块，分别表示启动和关闭时的操作
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时执行
    # 申明引用全局变量，在函数中被初始化，并在整个应用中使用
    global model, embeddings, vectorstore, prompt, graph, CHROMADB_DIRECTORY, CHROMADB_COLLECTION_NAME
    global ONEAPI_API_BASE, ONEAPI_CHAT_MODEL, ONEAPI_EMBEDDING_MODEL
    # 根据自己实际情况选择调用model和embedding模型类型
    try:
        logger.info("---正在初始化模型、实例化Chroma对象、提取prompt模版、定义graph---")
        # （1）实例化一个oneapi客户端对象和embeddings处理模型
        model = ChatOpenAI(
            base_url=ONEAPI_API_BASE,
            api_key=ONEAPI_API_KEY,
            model=ONEAPI_CHAT_MODEL
            # temperature=0,# 发散的程度，一般为0
            # timeout=None,# 服务请求超时
            # max_retries=2,# 失败重试最大次数
        )
        embeddings = OpenAIEmbeddings(
            base_url=ONEAPI_API_BASE,
            api_key=ONEAPI_API_KEY,
            model=ONEAPI_EMBEDDING_MODEL,
            # deployment=ONEAPI_EMBEDDING_MODEL
        )

        # （2）实例化Chroma对象
        # 根据自己的实际情况调整persist_directory和collection_name
        vectorstore = Chroma(persist_directory=CHROMADB_DIRECTORY,
                             collection_name=CHROMADB_COLLECTION_NAME,
                             embedding_function=embeddings,
                             )
        # （3）提取prompt模版
        # prompt_template = PromptTemplate.from_file(PROMPT_TEMPLATE_TXT)
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", """
                你是一位经验丰富的医生，你的任务是根据下面的参考信息回答用户的问题。
                参考信息:
                    {sampLes}
                请用中文回答问题
            """),
            ("user", "{text}")
        ])

        # 构建图 指定State
        builder = StateGraph(State)
        # 添加Node
        builder.add_node("supervisor_node", supervisor_node)
        builder.add_node("guidance_node", guidance_node)
        builder.add_node("diagnosis_node", diagnosis_node)
        builder.add_node("error_node", error_node)
        builder.add_node("doctor_node",doctor_node)

        # 添加dge
        builder.add_edge(START, "supervisor_node")
        builder.add_conditional_edges("supervisor_node", routing_func, ["guidance_node", "diagnosis_node", "error_node", "doctor_node", END])
        builder.add_edge("guidance_node", "supervisor_node")
        builder.add_edge("diagnosis_node", "supervisor_node")
        builder.add_edge("error_node","supervisor_node")
        builder.add_edge("doctor_node", "supervisor_node")

        # 构建图
        checkpointer = InMemorySaver()
        graph = builder.compile(checkpointer = checkpointer)

    except Exception as e:
        logger.error(f"初始化过程中出错: {str(e)}")
        # raise 关键字重新抛出异常，以确保程序不会在错误状态下继续运行
        raise

    # yield 关键字将控制权交还给FastAPI框架，使应用开始运行
    # 分隔了启动和关闭的逻辑。在yield 之前的代码在应用启动时运行，yield 之后的代码在应用关闭时运行
    yield
    # 关闭时执行template
    logger.info("正在关闭...")

app = FastAPI(lifespan=lifespan)

# POST请求接口，与大模型进行知识问答
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    # 申明引用全局变量，在函数中被初始化，并在整个应用中使用
    if not model or not embeddings or not vectorstore or not graph:
        logger.error("服务未初始化")
        raise HTTPException(status_code=500, detail="服务未初始化")

    try:
        logger.info(f"收到聊天完成请求: {request}")
        query_prompt = request.messages[-1].content
        logger.info(f"用户问题是: {query_prompt}")

        # 调用graph进行查询
        config = {
            "configurable": {
                "thread_id": "1"
            }
        }
        result = await graph.ainvoke({"messages": [query_prompt]}, config)
        logger.info(f"---搜索结果---: {result}")
        formatted_response = str(format_response(result['messages'][-1].content))
        logger.info(f"---格式化的搜索结果---: {formatted_response}")

        # 处理流式响应
        if request.stream:
            # 定义一个异步生成器函数，用于生成流式数据
            async def generate_stream():
                # 为每个流式数据片段生成一个唯一的chunk_id
                chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
                # 将格式化后的响应按行分割
                lines = formatted_response.split('\n')
                # 历每一行，并构建响应片段
                for i, line in enumerate(lines):
                    # 创建一个字典，表示流式数据的一个片段
                    chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        # "model": request.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": line + '\n'}, # if i > 0 else {"role": "assistant", "content": ""},
                                "finish_reason": None
                            }
                        ]
                    }
                    # 将片段转换为JSON格式并生成
                    yield f"{json.dumps(chunk)}\n"
                    # 每次生成数据后，异步等待0.5秒
                    await asyncio.sleep(0.5)
                # 生成最后一个片段，表示流式响应的结束
                final_chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop"
                        }
                    ]
                }
                yield f"{json.dumps(final_chunk)}\n"

            # 返回fastapi.responses中StreamingResponse对象，流式传输数据
            # media_type设置为text/event-stream以符合SSE(Server-SentEvents) 格式
            return StreamingResponse(generate_stream(), media_type="text/event-stream")

        # 处理非流式响应处理
        else:
            response = ChatCompletionResponse(
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=Message(role="assistant", content=formatted_response),
                        finish_reason="stop"
                    )
                ]
            )
            logger.info(f"发送响应内容-: \n{response}")
            # 返回fastapi.responses中JSONResponse对象
            # model_dump()方法通常用于将Pydantic模型实例的内容转换为一个标准的Python字典，以便进行序列化
            return JSONResponse(content=response.model_dump())

    except Exception as e:
        logger.error(f"处理聊天完成时出错:\n Error:{str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    thread_id = datetime.now()
    logger.info(f"---thread_id: {thread_id}")
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    logger.info(f"---启动服务器(PORT: {PORT})---")
    uvicorn.run(app, host="0.0.0.0", port=PORT)