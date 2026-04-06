from dotenv import load_dotenv
import os

load_dotenv(override=True)


ONEAPI_API_BASE = os.getenv("ONEAPI_API_BASE")
ONEAPI_API_KEY = os.getenv("ONEAPI_API_KEY")
ONEAPI_CHAT_MODEL = os.getenv("ONEAPI_CHAT_MODEL")
ONEAPI_EMBEDDING_MODEL = os.getenv("ONEAPI_EMBEDDING_MODEL")