# models.py
import os
import logging
from typing import TypedDict, List, Annotated, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import add_messages
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Tải biến môi trường từ file .env
load_dotenv()

# ===== CẤU HÌNH LOGGING =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===== CẤU HÌNH API =====
# Đã tải từ .env, không cần gán cứng os.environ
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Cấu hình LangSmith
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

if LANGSMITH_API_KEY:
    os.environ["LANGCHAIN_TRACING"] = "true"
    os.environ["LANGCHAIN_ENDPOINT"] = LANGSMITH_ENDPOINT
    os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = LANGSMITH_PROJECT
    logger.info(f"LangSmith enabled - Project: {LANGSMITH_PROJECT}")
else:
    os.environ["LANGCHAIN_TRACING"] = "false"
    logger.warning("LangSmith disabled")

# Cấu hình RAG server
RAG_BASE_URL = os.getenv("RAG_BASE_URL", "http://localhost:8000")
RAG_TOKEN = os.getenv("RAG_TOKEN")

if not RAG_TOKEN or not GOOGLE_API_KEY or not TAVILY_API_KEY:
    logger.warning("Một hoặc nhiều API keys (GOOGLE, TAVILY, RAG_TOKEN) chưa được set trong .env")


# ===== ĐỊNH NGHĨA STATE =====
class CarAnalysisState(TypedDict):
    """State cho LangGraph - LangGraph tự động lưu state này qua MemorySaver"""
    messages: Annotated[List, add_messages]
    car_info: dict
    market_price: dict
    depreciation_info: dict
    final_analysis: str
    analysis_count: int
    needs_more_info: bool
    missing_fields: List[str]
    conversation_stage: str

# ===== KHỞI TẠO MODEL =====
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)


# ===== PYDANTIC SCHEMAS CHO STRUCTURED OUTPUT =====
class CarInfoSchema(BaseModel):
    car_model: Optional[str] = Field(None, description="Tên xe đầy đủ (vd: Toyota Vios)")
    year: Optional[str] = Field(None, description="Năm sản xuất (vd: 2018)")
    condition: Optional[str] = Field(None, description="Tình trạng: tốt/khá/trung bình/kém")
    mileage: Optional[int] = Field(None, description="Số km đã đi (vd: 60000)")
    damages: Optional[List[str]] = Field(default_factory=list, description="Danh sách hư hỏng cụ thể")
    additional_info: Optional[str] = Field(None, description="Thông tin bổ sung")

class MarketPriceSchema(BaseModel):
    price_range: str = Field(..., description="Khoảng giá cụ thể (vd: 300-350 triệu VNĐ)")
    average_price: str = Field(..., description="Giá trung bình (vd: 325 triệu VNĐ)")
    market_summary: str = Field(..., description="Tóm tắt tình hình thị trường 2-3 câu")

class DepreciationSchema(BaseModel):
    depreciation_percentage: str = Field(..., description="Phần trăm khấu hao (vd: 15%/năm)")
    depreciation_factors: List[str] = Field(default_factory=list, description="Các yếu tố ảnh hưởng khấu hao")
    calculation_method: str = Field(..., description="Phương pháp tính giá sau khấu hao")
    explanation: str = Field(..., description="Giải thích chi tiết về khấu hao")