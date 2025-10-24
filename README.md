# 🚗 API Phân Tích Xe Cũ v3.2

> API thông minh sử dụng FastAPI và LangGraph để phân tích và định giá xe cũ qua hội thoại đa lượt

API này tích hợp AI để thu thập thông tin xe, tìm kiếm giá thị trường, truy vấn dữ liệu khấu hao từ hệ thống RAG, và đưa ra phân tích chi tiết.

---

## ✨ Tính Năng Chính

### 🎯 Quản Lý Hội Thoại Thông Minh
- **Stateful Conversation**: Tự động theo dõi và duy trì ngữ cảnh qua `thread_id` (sử dụng MemorySaver)
- **Thu thập thông tin chủ động**: Phát hiện thông tin bắt buộc còn thiếu và hỏi lại người dùng
- **Hợp nhất dữ liệu**: Tự động gộp thông tin mới với thông tin cũ mà không làm mất dữ liệu

### ⚡ Hiệu Suất Cao
- **Xử lý song song**: Tìm kiếm giá thị trường và tính khấu hao đồng thời
- **Structured Output**: Sử dụng Pydantic để đảm bảo JSON response nhất quán
- **Tích hợp RAG**: Kết nối server RAG để lấy dữ liệu nghiệp vụ

### 🔍 Giám Sát & Debug
- **LangSmith Tracing**: Theo dõi chi tiết từng bước xử lý, metadata và tags

---

## 🏗️ Luồng Xử Lý

```mermaid
graph TD
    A[START] --> B{Kiểm tra lời chào}
    
    B -- "Chỉ là chào hỏi" --> C[Phản hồi chào]
    C --> Z[END - Chờ mô tả xe]
    
    B -- "Mô tả xe" --> D[Phân tích thông tin]
    D --> E{Kiểm tra đủ thông tin?}
    
    E -- "Thiếu thông tin" --> Z[END - Chờ bổ sung]
    
    E -- "Đủ thông tin" --> F[Kích hoạt tìm kiếm song song]
    
    F --> G[Tìm giá thị trường]
    F --> H[Tính khấu hao]
    
    G --> I[Kết hợp kết quả]
    H --> I
    
    I --> J[Phân tích cuối cùng]
    J --> K[END - Hoàn tất]
```

---

## 📁 Cấu Trúc Dự Án

```
project/
├── models.py           # State, Schemas, LLM config
├── tools.py           # Công cụ AI (analyze, search, RAG)
├── nodes.py           # Logic nodes cho LangGraph
├── main.py            # FastAPI app & workflow setup
├── requirements.txt   # Dependencies
└── .env              # API keys & config
```

### Chi tiết từng file:

**`models.py`**
- Định nghĩa `CarAnalysisState`
- Pydantic Schemas: `CarInfoSchema`, `MarketPriceSchema`, `DepreciationSchema`
- Khởi tạo LLM (ChatGoogleGenerativeAI)
- Load API keys và LangSmith config

**`tools.py`**
- `analyze_car_info`: Trích xuất và hợp nhất thông tin xe
- `search_market_price`: Tìm giá thị trường qua Tavily
- `get_depreciation_info`: Gọi RAG API

**`nodes.py`**
- Nodes: `greeting_node`, `analyze_car_node`, `search_market_node`, etc.
- Routers: `check_if_greeting`, `route_after_analyze`

**`main.py`**
- Compile workflow từ các nodes
- Khởi tạo MemorySaver
- Định nghĩa API endpoints
- Chạy uvicorn server

---

## 🛠️ Cài Đặt

### 1. Clone & Setup môi trường

```bash
# Clone repository
git clone [URL_DU_AN]
cd [TEN_THU_MUC]

# Tạo môi trường ảo
python -m venv venv

# Kích hoạt
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt**:
```
fastapi
uvicorn[standard]
langchain
langgraph
langchain-google-genai
langchain-community
langsmith
requests
python-dotenv
```

### 3. Cấu hình biến môi trường

Tạo file `.env`:

```env
# Google Gemini API
GOOGLE_API_KEY=AIzaSy...YOUR_KEY...

# Tavily Search API
TAVILY_API_KEY=tvly-dev-...YOUR_KEY...

# LangSmith (tùy chọn)
LANGSMITH_API_KEY=lsv2_pt_...YOUR_KEY...
LANGSMITH_PROJECT=ten-project-cua-ban

# RAG Server (BẮT BUỘC)
RAG_BASE_URL=http://localhost:8000
RAG_TOKEN=eyJhbGci...YOUR_RAG_TOKEN...
```

### 4. Chạy ứng dụng

```bash
# Đảm bảo RAG server đang chạy tại localhost:8000
# Sau đó chạy API:
uvicorn main:fastapi_app --host 0.0.0.0 --port 8001 --reload
```

✅ API sẵn sàng tại: **http://localhost:8001**  
📚 Swagger UI: **http://localhost:8001/docs**

---

## 🚀 Sử Dụng API

### 1️⃣ Phân tích xe - `POST /api/v1/analyze`

#### Bắt đầu hội thoại mới

**Request:**
```json
{
  "message": "Tôi muốn phân tích xe Toyota Vios 2018"
}
```

**Response:**
```json
{
  "thread_id": "thread-a1b2c3d4",
  "message": "📋 **Thông tin xe hiện tại:**\n- Model: Toyota Vios\n- Năm sản xuất: 2018\n\n⚠️ **Cần thêm thông tin:**\n- Số km đã đi\n\nVui lòng cung cấp thêm thông tin...",
  "car_info": {
    "car_model": "Toyota Vios",
    "year": "2018"
  },
  "needs_more_info": true
}
```

#### Tiếp tục hội thoại

**Request:**
```json
{
  "message": "Xe đi được 60,000 km và bị móp nhẹ cản sau",
  "thread_id": "thread-a1b2c3d4"
}
```

**Response:**
```json
{
  "thread_id": "thread-a1b2c3d4",
  "message": "============================================\n📋 **PHÂN TÍCH CUỐI CÙNG**\n============================================\n\n## 💰 GIÁ ĐỀ XUẤT\n...",
  "car_info": {
    "car_model": "Toyota Vios",
    "year": "2018",
    "mileage": 60000,
    "damages": ["móp nhẹ cản sau"]
  },
  "market_price": {
    "price_range": "300-350 triệu VNĐ",
    "avg_price": "325 triệu VNĐ"
  },
  "depreciation_info": {
    "depreciation_percentage": "15%/năm"
  },
  "final_analysis": "...",
  "analysis_count": 1,
  "needs_more_info": false
}
```

### 2️⃣ Xem lịch sử - `GET /api/v1/thread/{thread_id}/history`

**Request:**
```
GET /api/v1/thread/thread-a1b2c3d4/history
```

**Response:**
```json
{
  "thread_id": "thread-a1b2c3d4",
  "message_count": 4,
  "analysis_count": 1,
  "messages": [
    {
      "role": "user",
      "content": "Tôi muốn phân tích xe Toyota Vios 2018"
    },
    {
      "role": "assistant",
      "content": "📋 **Thông tin xe hiện tại:**..."
    }
  ],
  "car_info": {
    "car_model": "Toyota Vios",
    "year": "2018",
    "mileage": 60000
  }
}
```

### 3️⃣ Xóa thread - `DELETE /api/v1/thread/{thread_id}`

**Request:**
```
DELETE /api/v1/thread/thread-a1b2c3d4
```

**Response:**
```json
{
  "message": "Đã reset thread thread-a1b2c3d4",
  "thread_id": "thread-a1b2c3d4",
  "timestamp": "2024-10-27T10:30:00.123Z"
}
```

### 4️⃣ Kiểm tra sức khỏe - `GET /health`

**Request:**
```
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-10-27T10:30:00.123Z",
  "services": {
    "rag": "healthy",
    "tavily": "configured",
    "gemini": "configured"
  },
  "langsmith": {
    "enabled": true,
    "project": "ten-project-cua-ban"
  }
}
```

---

## 🔧 Cấu Hình Nâng Cao

### Tùy chỉnh LLM Model
Trong `models.py`, thay đổi model:
```python
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",  # hoặc gemini-1.5-flash
    temperature=0.7
)
```

### Tùy chỉnh RAG Endpoint
Trong `.env`:
```env
RAG_BASE_URL=https://your-rag-server.com
RAG_TOKEN=your_token_here
```

---

## 📊 Monitoring với LangSmith

Truy cập [smith.langchain.com](https://smith.langchain.com) để xem:
- Chi tiết từng bước xử lý
- Token usage
- Latency và performance metrics
- Error tracking

---

## 🐛 Troubleshooting

### Lỗi kết nối RAG
```
Error: Cannot connect to RAG server
```
**Giải pháp**: Kiểm tra RAG server đang chạy và `RAG_BASE_URL` đúng

### Lỗi API key
```
Error: Invalid API key
```
**Giải pháp**: Kiểm tra lại `.env` và đảm bảo các key hợp lệ

### Lỗi thread không tồn tại
```
Error: Thread not found
```
**Giải pháp**: Thread có thể đã bị xóa hoặc hết hạn, tạo thread mới

---

## 📝 License

[Thêm thông tin license của bạn]

## 🤝 Contributing

[Thêm hướng dẫn đóng góp]

## 📧 Contact

[Thêm thông tin liên hệ]

---

**Made with ❤️ using FastAPI, LangGraph & Google Gemini**