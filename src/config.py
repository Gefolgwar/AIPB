import json
import os

# Default relative coordinates (0.0 to 1.0) for regions of interest (ROIs) on a mock poker table.
DEFAULT_CONFIG = {
    "window_title_keyword": "Poker",  # Substring to match active window
    "rois": {
        "hero_cards": {
            "x1": 0.45, "y1": 0.70, "x2": 0.55, "y2": 0.85
        },
        "community_cards": {
            "x1": 0.30, "y1": 0.40, "x2": 0.70, "y2": 0.55
        },
        "pot_size": {
            "x1": 0.45, "y1": 0.32, "x2": 0.55, "y2": 0.38
        },
        "player_1_bet": {
            "x1": 0.25, "y1": 0.60, "x2": 0.35, "y2": 0.65
        },
        "player_2_bet": {
            "x1": 0.65, "y1": 0.60, "x2": 0.75, "y2": 0.65
        },
        "hero_stack": {
            "x1": 0.43, "y1": 0.83, "x2": 0.57, "y2": 0.88
        },
        "player_1_stack": {
            "x1": 0.06, "y1": 0.55, "x2": 0.20, "y2": 0.60
        },
        "player_2_stack": {
            "x1": 0.80, "y1": 0.55, "x2": 0.94, "y2": 0.60
        },
        "hero_active": {
            "x1": 0.43, "y1": 0.87, "x2": 0.57, "y2": 0.89
        },
        "player_1_active": {
            "x1": 0.06, "y1": 0.59, "x2": 0.20, "y2": 0.61
        },
        "player_2_active": {
            "x1": 0.80, "y1": 0.59, "x2": 0.94, "y2": 0.61
        },
        "button_seat_0": {
            "x1": 0.56, "y1": 0.78, "x2": 0.60, "y2": 0.82
        },
        "button_seat_1": {
            "x1": 0.17, "y1": 0.48, "x2": 0.21, "y2": 0.52
        },
        "button_seat_2": {
            "x1": 0.79, "y1": 0.48, "x2": 0.83, "y2": 0.52
        }
    }
}

class Config:
    def __init__(self, filepath=None):
        self.data = DEFAULT_CONFIG
        if filepath and os.path.exists(filepath):
            try:
                with open(filepath, "r") as f:
                    self.data = json.load(f)
            except Exception as e:
                print(f"Error loading config file: {e}. Using default config.")

    def get_window_title_keyword(self) -> str:
        return self.data.get("window_title_keyword", "Poker")

    def get_rois(self) -> dict:
        return self.data.get("rois", {})
