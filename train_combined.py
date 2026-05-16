from src.losses import CombinedLoss
from src.train_engine import train
import config

if __name__ == "__main__":
    train(CombinedLoss(config.NUM_CLASSES), run_name="combined", checkpoint_name="best_combined.pth")
