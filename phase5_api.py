import time
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- 1. THE CACHE ---
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

# Set the standard cache for local Windows testing
set_llm_cache(InMemoryCache())

# --- 2. IMPORT YOUR AGENT ---
from phase3_agent import app as agent_workflow

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class AnalystQuery(BaseModel):
    user_id: int

# --- 3. THE ENDPOINTS ---
@app.get("/", response_class=HTMLResponse)
async def get_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/investigate")
async def investigate_transaction(request: AnalystQuery):
    start_time = time.time()
    
    initial_state = {
        "user_id": request.user_id, 
        "raw_transactions": "", 
        "anomaly_score": 0.0, 
        "final_report": ""
    }
    final_state = agent_workflow.invoke(initial_state)
    
    latency = round(time.time() - start_time, 2)
    
    return {
        "user_id": request.user_id,
        "pytorch_anomaly_score": round(final_state["anomaly_score"], 4),
        "final_decision": final_state["final_report"],
        "latency_seconds": latency
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)