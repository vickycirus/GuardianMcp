import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import logging

# 1. LOGGING SETUP
logging.basicConfig(
    level=logging.DEBUG, 
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# 2. DUMMY DATA GENERATOR
def generate_dummy_data(num_rows=1000):
    logger.info(f"Generating {num_rows} rows of dummy bank transactions...")
    np.random.seed(42)
    
    # Simulating 3 numerical features: 
    # Normalized Amount (0-1), Hour of Day (0-23 scaled), Merchant Category (0-5 scaled)
    amounts = np.random.rand(num_rows) * 0.5
    hours = np.random.randint(0, 24, num_rows) / 24.0
    merchants = np.random.randint(0, 5, num_rows) / 5.0

    df = pd.DataFrame({
        "Amount": amounts,
        "Hour": hours,
        "Merchant": merchants
    })
    
    # Save to CSV for Phase 2 (MCP Server) to use
    df.to_csv("bank_transactions.csv", index=False)
    logger.debug(f"Data shape: {df.shape}")
    logger.info("Saved dummy data to 'bank_transactions.csv'")
    tensor_data = torch.tensor(df.values, dtype=torch.float32)
    return tensor_data

# 3. THE PYTORCH AUTOENCODER MODEL
class FraudAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(FraudAutoencoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid() # Keeps outputs bounded between 0 and 1
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# 4. TRAINING LOOP
def train_model(data_tensor):
    input_dim = data_tensor.shape[1]
    model = FraudAutoencoder(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    epochs = 100
    logger.info("Starting PyTorch Training Loop...")
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        reconstructed = model(data_tensor)
        loss = criterion(reconstructed, data_tensor)
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            logger.debug(f"Epoch [{epoch+1}/{epochs}] - Loss: {loss.item():.4f}")
            
    torch.save(model.state_dict(), "fraud_model.pth")
    logger.info("Training complete. Model saved locally as 'fraud_model.pth'")

# 5. EXECUTION
if __name__ == "__main__":
    
    training_data = generate_dummy_data(1000)
    train_model(training_data)