import sys
import os

# Append the project root to path to ensure robust relative imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.capture import WindowCapture
from src.visual_debugger import VisualDebugger

def main():
    print("========================================")
    print("  Universal Poker Scanner - Slice 1  ")
    print("========================================")

    # 1. Initialize Configuration
    config = Config()

    # 2. Initialize Window Capture Coordinator
    title_keyword = config.get_window_title_keyword()
    capture = WindowCapture(title_keyword)

    # 3. Start the Visual Debugger Loop
    debugger = VisualDebugger(config, capture)
    debugger.start_loop()

if __name__ == "__main__":
    main()
