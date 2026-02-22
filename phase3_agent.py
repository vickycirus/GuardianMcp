import logging
import json
import torch
import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from langsmith import traceable
from phase1_pytorch import FraudAutoencoder
from phase2_mcp import get_user_transactions

# 1. LOGGING SETUP
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


os.environ["GOOGLE_API_KEY"]="your key here"
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "your key here"
os.environ["LANGSMITH_PROJECT"] = "Guardian-MCP-Local"

# 2. LOAD THE PYTORCH ENGINE
logger.info("Loading PyTorch Autoencoder...")
pytorch_model = FraudAutoencoder(input_dim=3)
pytorch_model.load_state_dict(torch.load("fraud_model.pth", weights_only=True))
pytorch_model.eval() 

@traceable(run_type="tool", name="PyTorch Autoencoder")
def score_transaction(amount: float, hour: float, merchant: float) -> float:
    tensor_input = torch.tensor([[amount, hour, merchant]], dtype=torch.float32)
    with torch.no_grad():
        reconstructed = pytorch_model(tensor_input)
        loss = torch.nn.functional.mse_loss(reconstructed, tensor_input)
    return loss.item()

# 3. DEFINE THE LANGGRAPH STATE
class AgentState(TypedDict):
    user_id: int
    raw_transactions: str
    anomaly_score: float
    final_report: str

# 4. DEFINE THE GRAPH NODES
def fetch_data_node(state: AgentState):
    logger.debug(f"[NODE] Fetching data via MCP tool for User {state['user_id']}")
    raw_data = get_user_transactions(state["user_id"])
    logger.debug(f"[STATE MUTATION] raw_transactions updated")
    return {"raw_transactions": raw_data}

def pytorch_scoring_node(state: AgentState):
    logger.debug(f"[NODE] Running PyTorch Math Engine")
    try:
        data = json.loads(state["raw_transactions"])
        if "error" in data or "message" in data:
            return {"anomaly_score": 0.0}
            
        latest_txn = data[-1]
        score = score_transaction(latest_txn["Amount"], latest_txn["Hour"], latest_txn["Merchant"])
        
        logger.debug(f"[STATE MUTATION] anomaly_score updated to: {score:.4f}")
        return {"anomaly_score": score}
    except Exception as e:
        logger.error(f"Failed to parse data for scoring: {e}")
        return {"anomaly_score": 0.0}

def llm_report_node(state: AgentState):
    logger.debug(f"[NODE] Generating Final LLM Report using Gemini")
    
    # Initialize the Gemini model (using 1.5 Flash for high speed and low cost)
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
    
    prompt = f"""
    You are a Level-1 Bank Fraud Investigator. 
    Analyze the following data and PyTorch anomaly score to write a brief final decision.
    If the score is > 0.10, flag as HIGH RISK. Otherwise, CLEAR the transaction.
    
    User ID: {state['user_id']}
    Transaction Data: {state['raw_transactions']}
    PyTorch Fraud Score: {state['anomaly_score']}
    """
    
    response = llm.invoke([HumanMessage(content=prompt)])
    logger.debug(f"[STATE MUTATION] final_report generated")
    return {"final_report": response.content}

# 5. COMPILE THE LANGGRAPH STATE MACHINE
logger.info("Compiling LangGraph Workflow...")
workflow = StateGraph(AgentState)

workflow.add_node("fetch", fetch_data_node)
workflow.add_node("score", pytorch_scoring_node)
workflow.add_node("report", llm_report_node)

workflow.set_entry_point("fetch")
workflow.add_edge("fetch", "score")
workflow.add_edge("score", "report")
workflow.add_edge("report", END)

app = workflow.compile()
logger.info("Guardian-MCP Agent Ready.")

# 6. EXECUTION
if __name__ == "__main__":
    test_user_id = 42 
    logger.info(f"--- STARTING INVESTIGATION FOR USER {test_user_id} ---")
    
    initial_state = {"user_id": test_user_id, "raw_transactions": "", "anomaly_score": 0.0, "final_report": ""}
    
    final_state = app.invoke(initial_state)
    
    print("\n================ FINAL FRAUD REPORT ================")
    print(final_state["final_report"])
    print("====================================================\n")