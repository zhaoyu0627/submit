import torch.nn as nn
from src.train_engine import train

if __name__ == "__main__":
    train(nn.CrossEntropyLoss(), run_name="ce", checkpoint_name="best_ce.pth")
