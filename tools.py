# tools.py
import requests
import json
import logging
from typing import List
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from langsmith import traceable

# Import LLM và Schemas từ models.py
from models import (
    llm, 
    CarInfoSchema, 
    MarketPriceSchema, 
    DepreciationSchema, 
    RAG_BASE_URL, 
    RAG_TOKEN,
    logger
)

# ===== ĐỊNH NGHĨA TOOLS =====

@tool
@traceable(name="analyze_car_info_tool", run_type="tool")
def analyze_car_info(car_description: str, previous_info: dict = None) -> dict:
    """
    Phân tích thông tin xe từ mô tả của người dùng, kết hợp với thông tin trước đó nếu có.
    """
    context = ""
    if previous_info and any(previous_info.values()):
        context = f"\n\nThông tin xe đã có từ trước (Giữ lại và bổ sung thông tin mới):\n{json.dumps(previous_info, ensure_ascii=False, indent=2)}\n"
    
    prompt = f"""
Bạn là chuyên gia phân tích xe cũ. Hãy phân tích thông tin xe từ mô tả sau và KẾT HỢP với thông tin đã có (nếu có):
{context}
Mô tả mới từ người dùng: {car_description}

QUAN TRỌNG:
- Nếu có thông tin cũ, hãy GIỮ LẠI và BỔ SUNG thông tin mới.
- Chỉ cập nhật các trường có thông tin mới rõ ràng.
- Không xóa thông tin đã có trước đó.
- Trích xuất thông tin theo schema đã định nghĩa.
"""
    
    try:
        structured_llm = llm.with_structured_output(CarInfoSchema)
        response = structured_llm.invoke(prompt)
        new_info = response.model_dump() 
        
        if previous_info:
            merged_info = CarInfoSchema(**previous_info)
            update_data = new_info.copy()
            for key, value in update_data.items():
                if value is not None:
                    setattr(merged_info, key, value)

            final_info = merged_info.model_dump()
        else:
            final_info = new_info

        if final_info.get("year"):
            final_info["year"] = str(final_info["year"])
            
        return final_info

    except Exception as e:
        logger.error(f"Error analyzing car info: {e}", exc_info=True)
        return previous_info if previous_info else CarInfoSchema().model_dump()

@tool
@traceable(name="search_market_price_tool", run_type="tool")
def search_market_price(car_model: str, year: str) -> dict:
    """
    Tìm kiếm giá xe cũ trên thị trường Việt Nam bằng Tavily Search.
    """
    year = str(year)
    query = f"giá xe cũ {car_model} {year} Việt Nam"
    
    price_info = {
        "search_query": query,
        "sources": [],
        "price_range": "Đang phân tích...",
        "market_summary": ""
    }
    
    try:
        search_tool = TavilySearchResults(
            max_results=5,
            search_depth="advanced",
            include_answer=True
        )
        results = search_tool.invoke({"query": query})
        
        if isinstance(results, list) and results:
            for result in results[:3]:
                price_info["sources"].append({
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content": result.get("content", "")[:300]
                })
            
            context = "\n\n".join([
                f"Nguồn {i+1}: {s['content']}" 
                for i, s in enumerate(price_info["sources"])
            ])
            
            analysis_prompt = f"""
Dựa trên thông tin tìm kiếm về giá xe cũ, hãy phân tích và trích xuất thông tin:
{context}
"""
            
            structured_llm = llm.with_structured_output(MarketPriceSchema)
            analysis = structured_llm.invoke(analysis_prompt)
            price_analysis = analysis.model_dump()
            price_info.update(price_analysis)
        
        else:
             price_info.update({
                "price_range": "Không tìm thấy",
                "average_price": "N/A",
                "market_summary": "Không tìm thấy kết quả phù hợp."
            })

        return price_info
        
    except Exception as e:
        logger.error(f"Error searching market price: {e}", exc_info=True)
        return {
            **price_info,
            "price_range": "Không tìm thấy",
            "average_price": "N/A",
            "market_summary": f"Không thể tìm kiếm giá xe: {str(e)}"
        }

@tool
@traceable(name="get_depreciation_info_tool", run_type="tool")
def get_depreciation_info(car_model: str, year: str, condition: str, damages: List[str]) -> dict:
    """
    Lấy thông tin khấu hao từ hệ thống RAG dựa trên tình trạng xe.
    """
    year = str(year)
    damages_text = ", ".join(damages) if damages else "không có hư hỏng đặc biệt"
    query = f"Xe {car_model} đời {year}, tình trạng {condition}, với các hư hỏng: {damages_text}. Tỷ lệ khấu hao và cách tính giá là bao nhiêu?"
    
    default_error_response = {
        "success": False,
        "depreciation_percentage": "Không xác định",
        "depreciation_factors": [],
        "calculation_method": "N/A",
        "explanation": "Không thể kết nối đến hệ thống RAG"
    }

    if not RAG_TOKEN:
        logger.error("RAG_TOKEN is not set.")
        return {**default_error_response, "explanation": "Lỗi cấu hình: RAG_TOKEN chưa được cung cấp."}

    try:
        headers = {
            "Authorization": f"Bearer {RAG_TOKEN}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "query": query,
            "file_type": "public",
            "k": 3,
            "similarity_threshold": 0.7
        }
        
        response = requests.post(
            f"{RAG_BASE_URL}/documents/vector/search-with-llm",
            json=payload,
            headers=headers
        )
        
        if response.status_code == 200:
            data = response.json()
            llm_response = data.get("llm_response", "")
            contexts = data.get("contexts", [])
            
            extract_prompt = f"""
Từ phản hồi RAG sau, hãy trích xuất thông tin khấu hao:
{llm_response}
"""
            
            structured_llm = llm.with_structured_output(DepreciationSchema)
            extraction = structured_llm.invoke(extract_prompt)
            depreciation_data = extraction.model_dump()
            
            return {
                "success": True,
                "rag_response": llm_response,
                "contexts": contexts,
                **depreciation_data
            }
        
        logger.error(f"RAG API error: {response.status_code} - {response.text}")
        return {**default_error_response, "error": f"RAG API error: {response.status_code}"}
        
    except requests.exceptions.Timeout:
        logger.error("RAG API timeout")
        return {**default_error_response, "error": "Timeout", "explanation": "Hết thời gian chờ kết nối RAG"}
    except requests.exceptions.ConnectionError:
        logger.error(f"RAG Connection Error at {RAG_BASE_URL}")
        return {**default_error_response, "error": "ConnectionError", "explanation": f"Không thể kết nối đến RAG server tại {RAG_BASE_URL}"}
    except Exception as e:
        logger.error(f"Error getting depreciation info: {e}", exc_info=True)
        return {**default_error_response, "error": str(e), "explanation": f"Lỗi hệ thống: {str(e)}"}

# Danh sách tools để export
tools = [analyze_car_info, search_market_price, get_depreciation_info]