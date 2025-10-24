# main.py
import uvicorn
import uuid
import time
import requests
from datetime import datetime
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

# Import các thành phần từ các file khác
from models import (
    logger, 
    CarAnalysisState, 
    llm, 
    LANGSMITH_API_KEY, 
    LANGSMITH_PROJECT, 
    RAG_BASE_URL
)
# from tools import tools # Không cần import tools nếu không bind
from nodes import (
    greeting_node, 
    analyze_car_node, 
    parallel_search_trigger, 
    search_market_node, 
    search_depreciation_node, 
    combine_results_node, 
    final_analysis_node, 
    check_if_greeting, 
    route_after_analyze
)

# ===== XÂY DỰNG GRAPH =====

workflow = StateGraph(CarAnalysisState)

# Thêm các node
workflow.add_node("greeting", greeting_node)
workflow.add_node("analyze_car", analyze_car_node)
workflow.add_node("parallel_search_trigger", parallel_search_trigger)
workflow.add_node("search_market", search_market_node)
workflow.add_node("search_depreciation", search_depreciation_node)
workflow.add_node("combine_results", combine_results_node)
workflow.add_node("final_analysis", final_analysis_node)

# Từ START, tự động phân loại
workflow.add_conditional_edges(
    START,
    check_if_greeting,
    {
        "greeting": "greeting",
        "analyze_car": "analyze_car"
    }
)

# Greeting xong -> END (chờ user nhập thông tin xe)
workflow.add_edge("greeting", END)

# Analyze car -> kiểm tra đủ thông tin chưa
workflow.add_conditional_edges(
    "analyze_car",
    route_after_analyze,
    {
        "parallel_search": "parallel_search_trigger", 
        "end": END
    }
)

# PARALLEL EXECUTION
workflow.add_edge("parallel_search_trigger", "search_market")
workflow.add_edge("parallel_search_trigger", "search_depreciation")
workflow.add_edge("search_market", "combine_results")
workflow.add_edge("search_depreciation", "combine_results")

# Sau khi kết hợp -> phân tích cuối cùng
workflow.add_edge("combine_results", "final_analysis")
workflow.add_edge("final_analysis", END)

# Compile với MemorySaver
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)


# ===== FASTAPI APPLICATION =====

fastapi_app = FastAPI(
    title="Car Analysis API",
    description="API phân tích và định giá xe cũ với context management được cải thiện",
    version="3.2.0 (Fixed)"
)

# ===== PYDANTIC MODELS (API) =====

class CarAnalysisRequest(BaseModel):
    message: str = Field(..., description="Mô tả xe hoặc câu hỏi của người dùng")
    thread_id: Optional[str] = Field(None, description="ID thread để theo dõi conversation")
    user_id: Optional[str] = Field(None, description="ID người dùng (optional)")
    
    class Config:
        json_schema_extra = { # Sửa: pydantic v2 dùng 'json_schema_extra'
            "example": {
                "message": "Toyota Vios 2018, số tự động, đã đi 60,000km",
                "thread_id": "user-123-thread-1",
                "user_id": "user-001"
            }
        }

class CarAnalysisResponse(BaseModel):
    thread_id: str
    user_id: Optional[str]
    timestamp: str
    message: str
    car_info: Optional[dict] = None
    market_price: Optional[dict] = None
    depreciation_info: Optional[dict] = None
    final_analysis: Optional[str] = None
    processing_time: float
    analysis_count: int
    conversation_stage: Optional[str] = None
    needs_more_info: bool
    missing_fields: List[str]

class HealthCheckResponse(BaseModel):
    status: str
    timestamp: str
    services: dict
    langsmith: dict

class DeleteThreadResponse(BaseModel):
    message: str
    thread_id: str
    timestamp: str

# ===== API ENDPOINTS =====

@fastapi_app.get("/", response_model=dict)
async def root():
    return {
        "service": "Car Analysis API",
        "version": "3.2.0 (Fixed)",
        "status": "running",
        "endpoints": {
            "analyze": "/api/v1/analyze",
            "health": "/health",
            "thread_history": "/api/v1/thread/{thread_id}/history",
            "delete_thread": "/api/v1/thread/{thread_id}"
        }
    }

@fastapi_app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    rag_status = "unknown"
    try:
        response = requests.get(f"{RAG_BASE_URL}/health", timeout=5)
        rag_status = "healthy" if response.status_code == 200 else "unhealthy"
    except Exception as e:
        logger.error(f"RAG health check failed: {e}")
        rag_status = "unreachable"
    
    langsmith_status = {
        "enabled": bool(LANGSMITH_API_KEY),
        "project": LANGSMITH_PROJECT if LANGSMITH_API_KEY else None
    }
    
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        services={
            "rag": rag_status,
            "tavily": "configured",
            "gemini": "configured"
        },
        langsmith=langsmith_status
    )

@fastapi_app.post("/api/v1/analyze", response_model=CarAnalysisResponse)
@traceable(name="analyze_car_api_endpoint", run_type="chain")
async def analyze_car_api(request: CarAnalysisRequest):
    """
    Endpoint phân tích xe với context management được cải thiện
    """
    start_time = time.time()
    
    thread_id = request.thread_id or f"thread-{uuid.uuid4()}"
    
    if LANGSMITH_API_KEY:
        try:
            current_run = get_current_run_tree()
            if current_run:
                run_id = str(current_run.id)
                logger.info(f"LangSmith Run ID: {run_id} | Thread: {thread_id}")
        except Exception as e:
            logger.warning(f"Cannot get LangSmith run: {e}")
    
    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "metadata": {
            "user_id": request.user_id,
            "message": request.message[:100]
        },
        "tags": ["car-analysis", f"thread:{thread_id}"]
    }
    
    input_state = {
        "messages": [HumanMessage(content=request.message)]
    }
    
    final_state = None
    
    try:
        for step in app.stream(input_state, config):
            for node_name, node_state in step.items():
                if node_name != "__end__":
                    if node_state:
                        logger.info(f"Node: {node_name} | Thread: {thread_id}")
                        final_state = node_state
                    else:
                        logger.info(f"Node: {node_name} | Thread: {thread_id} | State: None")
        
        processing_time = time.time() - start_time
        
        if not final_state:
            logger.error(f"Stream finished but final_state is None for thread {thread_id}")
            current_state_snap = app.get_state(config)
            final_state = current_state_snap.values if current_state_snap else {}

        final_message = final_state["messages"][-1].content if final_state and final_state.get("messages") else "Không có phản hồi"
        
        return CarAnalysisResponse(
            thread_id=thread_id,
            user_id=request.user_id,
            timestamp=datetime.now().isoformat(),
            message=final_message,
            car_info=final_state.get("car_info"),
            market_price=final_state.get("market_price"),
            depreciation_info=final_state.get("depreciation_info"),
            final_analysis=final_state.get("final_analysis"),
            processing_time=round(processing_time, 2),
            analysis_count=final_state.get("analysis_count", 0),
            conversation_stage=final_state.get("conversation_stage"),
            needs_more_info=final_state.get("needs_more_info", False),
            missing_fields=final_state.get("missing_fields", [])
        )
        
    except Exception as e:
        logger.error(f"Error in analyze_car_api: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích: {str(e)}")

@fastapi_app.get("/api/v1/thread/{thread_id}/history")
async def get_thread_history(thread_id: str):
    """Lấy lịch sử conversation của một thread"""
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = app.get_state(config)
        
        if not state or not state.values:
            raise HTTPException(status_code=404, detail=f"Thread {thread_id} không tồn tại")
        
        messages = state.values.get("messages", [])
        
        return {
            "thread_id": thread_id,
            "message_count": len(messages),
            "analysis_count": state.values.get("analysis_count", 0),
            "conversation_stage": state.values.get("conversation_stage", "unknown"),
            "needs_more_info": state.values.get("needs_more_info", False),
            "missing_fields": state.values.get("missing_fields", []),
            "messages": [
                {
                    "role": "user" if isinstance(msg, HumanMessage) else "assistant",
                    "content": msg.content,
                    "type": type(msg).__name__
                }
                for msg in messages
            ],
            "car_info": state.values.get("car_info"),
            "market_price": state.values.get("market_price"),
            "depreciation_info": state.values.get("depreciation_info")
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting thread history: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Lỗi lấy lịch sử: {str(e)}")

@fastapi_app.delete("/api/v1/thread/{thread_id}", response_model=DeleteThreadResponse)
async def delete_thread(thread_id: str):
    """Xóa (Reset) thread và toàn bộ lịch sử conversation"""
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = app.get_state(config)
        
        if not state or not state.values:
            raise HTTPException(status_code=404, detail=f"Thread {thread_id} không tồn tại")
        
        empty_state_values = CarAnalysisState(
            messages=[],
            car_info={},
            market_price={},
            depreciation_info={},
            final_analysis="",
            analysis_count=0,
            needs_more_info=False,
            missing_fields=[],
            conversation_stage="deleted"
        )
        
        app.update_state(config, empty_state_values, as_node="delete_thread")
        
        logger.info(f"Thread {thread_id} has been reset.")
        
        return DeleteThreadResponse(
            message=f"Đã reset thread {thread_id}",
            thread_id=thread_id,
            timestamp=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting thread: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Lỗi xóa thread: {str(e)}")

@fastapi_app.get("/api/v1/threads")
async def list_threads():
    """Liệt kê tất cả threads"""
    return {
        "message": "MemorySaver lưu in-memory, không có API list threads",
        "suggestion": "Để persist threads, hãy dùng SqliteSaver hoặc PostgresSaver",
        "timestamp": datetime.now().isoformat()
    }

# ===== MAIN =====
if __name__ == "__main__":
    logger.info("="*60)
    logger.info("Starting Car Analysis API server v3.2 (Modular)...")
    logger.info(f"LangSmith: {'ENABLED ✓' if LANGSMITH_API_KEY else 'DISABLED ✗'}")
    logger.info(f"RAG Server: {RAG_BASE_URL}")
    logger.info("="*60)
    uvicorn.run(fastapi_app, host="0.0.0.0", port=8001)