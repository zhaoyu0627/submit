from src.losses import DiceLoss
from src.train_engine import train
import config

if __name__ == "__main__":
    train(DiceLoss(config.NUM_CLASSES), run_name="dice", checkpoint_name="best_dice.pth")
