import json
import logging
import pandas as pd
import numpy as np
from fastmcp import FastMCP

# 1. LOGGING SETUP
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# 2. INITIALIZE MCP SERVER
mcp = FastMCP("FraudDataBridge")

# 3. LOAD THE DATA
logger.info("Starting up Guardian-MCP Data Bridge...")
try:
    df = pd.read_csv("bank_transactions.csv")
    
    # Phase 1 generated raw transactions. Let's simulate 50 different users.
    np.random.seed(42)
    df['user_id'] = np.random.randint(1, 51, df.shape[0])
    
    logger.info(f"Successfully loaded {df.shape[0]} transactions and assigned User IDs.")
except FileNotFoundError:
    logger.error("Could not find 'bank_transactions.csv'. Did Phase 1 finish running?")
    df = pd.DataFrame() 

# 4. DEFINE THE SECURE TOOL
@mcp.tool()
def get_user_transactions(user_id: int) -> str:
    """Fetches the recent transaction history for a specific bank user ID."""
    logger.debug(f"MCP Tool Triggered: get_user_transactions for user_id={user_id}")
    
    if df.empty:
        logger.error("Database is empty or missing.")
        return json.dumps({"error": "Database unavailable."})
        
    user_data = df[df['user_id'] == user_id]
    logger.debug(f"Found {len(user_data)} total records for User {user_id}")
    
    if user_data.empty:
        return json.dumps({"message": f"No transactions found for User {user_id}."})
        
    #To save LLM tokens, we prune the context  and only return the 5 most recent transactions.
    recent_txns = user_data.tail(5).to_dict(orient="records")
    
    logger.debug(f"Returning {len(recent_txns)} records to the agent.")
    return json.dumps(recent_txns)

# 5. EXECUTION
if __name__ == "__main__":
    logger.info("Initializing FastMCP server on stdio transport...")
    mcp.run()