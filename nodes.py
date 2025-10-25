# nodes.py
import logging
from typing import Literal
from langchain_core.messages import AIMessage
from langsmith import traceable

# Import State, LLM và logger từ models.py
from models import CarAnalysisState, llm, logger
# Import các tool functions từ tools.py
from tools import analyze_car_info, search_market_price, get_depreciation_info

# ===== ĐỊNH NGHĨA CÁC NODE =====

@traceable(name="greeting_node", run_type="chain")
def greeting_node(state: CarAnalysisState) -> CarAnalysisState:
    """Node chào hỏi và giới thiệu"""
    analysis_count = state.get("analysis_count", 0)
    
    context_info = ""
    if analysis_count > 0:
        context_info = f"\n\n📊 **Lịch sử của bạn:** Bạn đã phân tích {analysis_count} xe trong session này."
    
    greeting_text = f"""
👋 Xin chào! Tôi là trợ lý AI chuyên phân tích và định giá xe cũ.{context_info}

🔧 **Chức năng của tôi:**
- 🔍 Phân tích thông tin xe từ mô tả của bạn
- 💰 Tìm kiếm giá thị trường hiện tại
- 📊 Tính toán khấu hao từ hệ thống RAG
- 💡 Đưa ra giá đề xuất và khuyến nghị
- 🧠 Ghi nhớ toàn bộ conversation

📝 **Cách sử dụng:**
Hãy mô tả xe của bạn bao gồm:
- Tên xe (model, hãng) - **BẮT BUỘC**
- Năm sản xuất - **BẮT BUỘC**
- Số km đã đi (nếu biết)
- Tình trạng và các hư hỏng (nếu có)

**Ví dụ:** "Toyota Vios 2018, số tự động, đã đi 60,000km, có trầy xước nhẹ ở cản trước"

Bạn muốn phân tích xe nào? 🚗
"""
    
    return {
        "messages": [AIMessage(content=greeting_text)],
        "conversation_stage": "greeting_done"
    }

@traceable(name="analyze_car_node", run_type="chain")
def analyze_car_node(state: CarAnalysisState) -> CarAnalysisState:
    """Node phân tích thông tin xe và kiểm tra đầy đủ thông tin"""
    messages = state.get("messages", [])
    user_input = messages[-1].content if messages else ""
    
    previous_car_info = state.get("car_info", {})
    
    # Gọi tool function đã import
    car_info = analyze_car_info.invoke({
        "car_description": user_input,
        "previous_info": previous_car_info
    })
    
    missing_fields = []
    required_fields = {
        "car_model": "tên xe/model",
        "year": "năm sản xuất",
        "mileage": "số km đã đi",
        "condition": "tình trạng",
        "damages": "hư hỏng"
    }
    
    for field, field_name in required_fields.items():
        value = car_info.get(field)
        if not value or value in [None, "null", "Không xác định", "N/A"]:
            missing_fields.append(field_name)
    
    info_summary = "📋 **Thông tin xe hiện tại:**\n"
    info_summary += f"- **Model**: {car_info.get('car_model') or '❌ Chưa có'}\n"
    info_summary += f"- **Năm sản xuất**: {car_info.get('year') or '❌ Chưa có'}\n"
    info_summary += f"- **Tình trạng**: {car_info.get('condition') or '⚠️ Chưa rõ'}\n"
    info_summary += f"- **Số km**: {car_info.get('mileage') or '⚠️ Chưa rõ'}\n"
    damages = car_info.get('damages', [])
    info_summary += f"- **Hư hỏng**: {', '.join(damages) if damages else '⚠️ Chưa rõ'}\n"
    
    if missing_fields:
        missing_text = " và ".join(missing_fields)
        ask_more_msg = AIMessage(
            content=f"{info_summary}\n"
                    f"⚠️ **Cần bổ sung thông tin bắt buộc:**\n\n"
                    f"🔴 Thiếu: **{missing_text}**\n\n"
                    f"💡 Ví dụ: 'Xe Vios đời 2018' hoặc 'Năm 2020, xe Camry'\n\n"
                    f"Vui lòng cung cấp thông tin còn thiếu."
        )
        
        return {
            "messages": [ask_more_msg],
            "car_info": car_info,
            "needs_more_info": True,
            "missing_fields": missing_fields,
            "conversation_stage": "collecting_info"
        }
    
    analysis_msg = AIMessage(
        content=f"{info_summary}\n"
                f"✅ **Thông tin đầy đủ!** Đang tiến hành phân tích...\n"
                f"⏳ Tìm kiếm giá thị trường và tính khấu hao song song..."
    )
    
    return {
        "messages": [analysis_msg],
        "car_info": car_info,
        "needs_more_info": False,
        "missing_fields": [],
        "conversation_stage": "info_complete"
    }

@traceable(name="search_market_node", run_type="chain")
def search_market_node(state: CarAnalysisState) -> CarAnalysisState:
    """Node tìm kiếm giá thị trường"""
    car_info = state.get("car_info", {})
    
    car_model = car_info.get("car_model") or "Unknown"
    year = car_info.get("year") or "Unknown"
    
    if car_model == "Unknown" or year == "Unknown":
        logger.warning(f"⚠️ Cannot search market price - missing info: model={car_model}, year={year}")
        return {
            "market_price": {
                "search_query": f"{car_model} {year}",
                "sources": [],
                "price_range": "Không thể tìm kiếm - thiếu thông tin",
                "average_price": "N/A",
                "market_summary": "Cần cung cấp tên xe và năm sản xuất để tìm kiếm giá"
            }
        }
    
    logger.info(f"🔍 Searching market price for {car_model} {year}")
    # Gọi tool function đã import
    market_price = search_market_price.invoke({"car_model": car_model, "year": year})
    logger.info(f"✅ Market price found: {market_price.get('price_range', 'N/A')}")
    
    return {"market_price": market_price}

@traceable(name="search_depreciation_node", run_type="chain")
def search_depreciation_node(state: CarAnalysisState) -> CarAnalysisState:
    """Node tìm kiếm khấu hao từ RAG"""
    car_info = state.get("car_info", {})
    
    car_model = car_info.get("car_model") or "Unknown"
    year = car_info.get("year") or "Unknown"
    condition = car_info.get("condition") or "trung bình"
    damages = car_info.get("damages") or []
    
    if car_model == "Unknown" or year == "Unknown":
        logger.warning(f"⚠️ Cannot search depreciation - missing info: model={car_model}, year={year}")
        return {
            "depreciation_info": {
                "success": False,
                "error": "Missing required information",
                "depreciation_percentage": "Không xác định",
                "depreciation_factors": [],
                "calculation_method": "N/A",
                "explanation": "Cần cung cấp tên xe và năm sản xuất để tính khấu hao"
            }
        }
    
    logger.info(f"📊 Searching depreciation for {car_model} {year}")
    # Gọi tool function đã import
    depreciation_info = get_depreciation_info.invoke({
        "car_model": car_model,
        "year": year,
        "condition": condition,
        "damages": damages
    })
    logger.info(f"✅ Depreciation found: {depreciation_info.get('depreciation_percentage', 'N/A')}")
    
    return {"depreciation_info": depreciation_info}

@traceable(name="combine_results_node", run_type="chain")
def combine_results_node(state: CarAnalysisState) -> CarAnalysisState:
    """Node kết hợp kết quả từ 2 node song song"""
    market_price = state.get("market_price", {})
    depreciation_info = state.get("depreciation_info", {})
    
    combined_msg = AIMessage(
        content=f"⚡ **Đã hoàn thành tìm kiếm song song:**\n\n"
                f"🔍 **Giá thị trường:**\n"
                f"- Khoảng giá: {market_price.get('price_range', 'N/A')}\n"
                f"- Giá TB: {market_price.get('average_price', 'N/A')}\n"
                f"- Tóm tắt: {market_price.get('market_summary', 'N/A')}\n\n"
                f"📊 **Khấu hao:**\n"
                f"- Tỷ lệ: {depreciation_info.get('depreciation_percentage', 'N/A')}\n"
                f"- Phương pháp: {depreciation_info.get('calculation_method', 'N/A')}\n\n"
                f"🔄 Đang tổng hợp phân tích cuối cùng..."
    )
    
    return {
        "messages": [combined_msg],
        "conversation_stage": "analyzing"
    }

@traceable(name="final_analysis_node", run_type="chain")
def final_analysis_node(state: CarAnalysisState) -> CarAnalysisState:
    """Node tổng hợp phân tích cuối cùng"""
    car_info = state["car_info"]
    market_price = state["market_price"]
    depreciation_info = state["depreciation_info"]
    analysis_count = state.get("analysis_count", 0)
    
    synthesis_prompt = f"""
Bạn là chuyên gia định giá xe cũ. Hãy tổng hợp phân tích cuối cùng:

**THÔNG TIN XE:**
- Model: {car_info.get('car_model')}
- Năm: {car_info.get('year')}
- Số km: {car_info.get('mileage', 'Chưa rõ')}
- Tình trạng: {car_info.get('condition', 'Chưa rõ')}
- Hư hỏng: {', '.join(car_info.get('damages', [])) or 'Không có'}

**GIÁ THỊ TRƯỜNG:**
- Khoảng giá: {market_price.get('price_range')}
- Giá trung bình: {market_price.get('average_price')}
- Tóm tắt: {market_price.get('market_summary')}

**KHẤU HAO:**
- Tỷ lệ: {depreciation_info.get('depreciation_percentage')}
- Phương pháp: {depreciation_info.get('calculation_method')}
- Giải thích: {depreciation_info.get('explanation')}

Hãy đưa ra phân tích cuối cùng bao gồm:
## 💰 GIÁ ĐỀ XUẤT
[Tính toán giá cuối cùng dựa trên giá thị trường và khấu hao]
## 📊 PHÂN TÍCH CHI TIẾT
[Giải thích cách tính giá, các yếu tố ảnh hưởng]
## 💡 KHUYẾN NGHỊ
[Lời khuyên cho người mua/bán]

Viết rõ ràng, chuyên nghiệp, dễ hiểu.
"""
    
    try:
        final_response = llm.invoke(synthesis_prompt)
        final_analysis = final_response.content
        
    except Exception as e:
        logger.error(f"Error in final analysis: {e}", exc_info=True)
        final_analysis = f"Lỗi tổng hợp: {str(e)}"
    
    final_msg = AIMessage(
        content=f"\n{'='*60}\n📋 **PHÂN TÍCH CUỐI CÙNG**\n{'='*60}\n\n{final_analysis}\n\n"
                f"✅ Hoàn tất phân tích! Bạn có muốn phân tích xe khác không?"
    )
    
    return {
        "messages": [final_msg],
        "final_analysis": final_analysis,
        "analysis_count": analysis_count + 1,
        "conversation_stage": "completed"
    }


# ===== CÁC HÀM ROUTER =====

def check_if_greeting(state: CarAnalysisState) -> Literal["greeting", "analyze_car"]:
    """Router: Kiểm tra xem message có phải là lời chào không"""
    messages = state.get("messages", [])
    if not messages:
        return "greeting"
    
    stage = state.get("conversation_stage", "")
    if stage in ["collecting_info", "info_complete"]:
        return "analyze_car"
    
    user_input = messages[-1].content.lower()
    greeting_keywords = ["xin chào", "chào", "hello", "hi", "hey", "chao"]
    
    if len(user_input) < 20 and any(keyword in user_input for keyword in greeting_keywords):
        return "greeting"
    
    return "analyze_car"

def route_after_analyze(state: CarAnalysisState) -> Literal["parallel_search", "end"]:
    """Route sau khi phân tích xe - kiểm tra có đủ thông tin không"""
    needs_more = state.get("needs_more_info", False)
    
    if needs_more:
        logger.info("Route: needs_more_info -> END (waiting for user input)")
        return "end"
    else:
        logger.info("Route: has_enough_info -> parallel_search_trigger")
        return "parallel_search" 

@traceable(name="parallel_search_trigger", run_type="chain")
def parallel_search_trigger(state: CarAnalysisState) -> CarAnalysisState:
    """Node trung gian để trigger parallel execution"""
    logger.info("⚡ Triggering parallel search for market price and depreciation")
    return {}