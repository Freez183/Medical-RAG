# 功能说明：将PDF文件进行向量计算并持久化存储到向量数据库（chroma）

# 引入相关库
import json
import logging
from openai import OpenAI
import chromadb
import uuid
from tools import pdfSplit_Ch
from datetime import datetime
from env_utils import ONEAPI_API_BASE, ONEAPI_API_KEY, ONEAPI_EMBEDDING_MODEL


# 设置日志模版
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename=f"runtime/logs/app-{datetime.now().date()}.log",
    filemode='a',
    encoding='utf-8'
)
logger = logging.getLogger(__name__)

# 测试的pdf文件路径
INPUT_PDF = "input/诊断学.pdf"

# 指定文件中待处理的页码，全部页码则填None
PAGE_NUMBERS=None
PAGE_NUMBERS=list(range(75, 186))

# 指定向量数据库chromaDB的存储位置和集合
CHROMADB_DIRECTORY = "chromaDB"  # chromaDB向量数据库的持久化路径
CHROMADB_COLLECTION_NAME = "diagnosis"  # 待查询的chromaDB向量数据库的集合名称

# get_embeddings方法计算向量
def get_embeddings(texts):
    global ONEAPI_API_BASE, ONEAPI_API_KEY, ONEAPI_EMBEDDING_MODEL
    try:
        # 初始化非OpenAI的Embedding模型
        client = OpenAI(
            base_url=ONEAPI_API_BASE,
            api_key=ONEAPI_API_KEY
        )
        data = client.embeddings.create(input=texts,model=ONEAPI_EMBEDDING_MODEL).data
        return [x.embedding for x in data]
    except Exception as e:
        logger.info(f"生成向量时出错: {e}")
        return []



# 对文本按批次进行向量计算
def generate_vectors(data, max_batch_size = 25):
    results = []
    for i in range(0, len(data), max_batch_size):
        batch = data[i:i + max_batch_size]
        # 调用向量生成get_embeddings方法  根据调用的API不同进行选择
        response = get_embeddings(batch)
        results.extend(response)
    return results


# 封装向量数据库chromadb类，提供两种方法
class MyVectorDBConnector:
    def __init__(self, collection_name, embedding_fn):
        # 申明使用全局变量
        global CHROMADB_DIRECTORY
        # 实例化一个chromadb对象
        # 设置一个文件夹进行向量数据库的持久化存储  路径为当前文件夹下chromaDB文件夹
        chroma_client = chromadb.PersistentClient(path=CHROMADB_DIRECTORY)
        # 创建一个collection数据集合
        # get_or_create_collection()获取一个现有的向量集合，如果该集合不存在，则创建一个新的集合
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name)
        # embedding处理函数
        self.embedding_fn = embedding_fn

    # 添加文档到集合
    # 文档通常包括文本数据和其对应的向量表示，这些向量可以用于后续的搜索和相似度计算
    def add_documents(self, documents):
        logger.info(f"add documents count: {len(documents)}")
        logger.info(f"add documents: {json.dumps(documents, ensure_ascii=False, indent=2)}")
        self.collection.add(
            embeddings=self.embedding_fn(documents),  # 调用函数计算出文档中文本数据对应的向量
            documents=documents,  # 文档的文本数据
            ids=[str(uuid.uuid4()) for i in range(len(documents))]  # 文档的唯一标识符 自动生成uuid,128位  
        )
        
    # 检索向量数据库，返回包含查询结果的对象或列表，这些结果包括最相似的向量及其相关信息
    # query：查询文本
    # top_n：返回与查询向量最相似的前 n 个向量
    def search(self, query, top_n):
        try:
            results = self.collection.query(
                # 计算查询文本的向量，然后将查询文本生成的向量在向量数据库中进行相似度检索
                query_embeddings=self.embedding_fn([query]),
                n_results=top_n
            )
            return results
        except Exception as e:
            logger.info(f"检索向量数据库时出错: {e}")
            return []


# 封装文本预处理及灌库方法  提供外部调用
def vectorStoreSave():
    global CHROMADB_COLLECTION_NAME, INPUT_PDF, PAGE_NUMBERS
    # 1、获取处理后的文本数据
    # 演示测试对指定的全部页进行处理，其返回值为划分为段落的文本列表
    paragraphs = pdfSplit_Ch.getParagraphs(
        filename=INPUT_PDF,
        page_numbers=PAGE_NUMBERS,
        min_line_length=1
    )

    # 2、将文本片段灌入向量数据库
    # 实例化一个向量数据库对象
    # 其中，传参collection_name为集合名称, embedding_fn为向量处理函数
    vector_db = MyVectorDBConnector(CHROMADB_COLLECTION_NAME, generate_vectors)
    # 向向量数据库中添加文档（文本数据、文本数据对应的向量数据）
    vector_db.add_documents(paragraphs)

    # 3、封装检索接口进行检索测试
    user_query = "张三九的基本信息是什么"
    # 将检索出的5个近似的结果
    # search_results = vector_db.search(user_query, 5)
    # logger.info(f"检索向量数据库的结果: {search_results}")



if __name__ == "__main__":
    # 测试文本预处理及灌库
    # vectorStoreSave()

    # 测试信息
    user_query = "头痛怎么办？"
    vector_db = MyVectorDBConnector(CHROMADB_COLLECTION_NAME, generate_vectors)
    search_results = vector_db.search(user_query, 10)
    logger.info(f"检索测试结果: {json.dumps(search_results, ensure_ascii=False, indent=2)}")


    # chroma_client = chromadb.PersistentClient(path=CHROMADB_DIRECTORY)
    # print(chroma_client.get_collection(CHROMADB_COLLECTION_NAME).query(
    #     query_texts=["张三九的基本信息是什么"],
    #     n_results=1
    # ))
    # print(chroma_client.get_collection(CHROMADB_COLLECTION_NAME).count())


