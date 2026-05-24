import cv2
import numpy as np
from typing import Dict, Tuple, Optional

class TableTracker:
    def __init__(self):
        # Yellow timebank color range in HSV space
        self.yellow_lower = np.array([15, 100, 100])
        self.yellow_upper = np.array([45, 255, 255])

    def detect_dealer_button(self, img: np.ndarray, capture_coords_fn) -> Optional[int]:
        """
        Detects which seat has the dealer button.
        Returns the seat index (0 for Hero, 1 for Player 1, 2 for Player 2) or None if not found.
        """
        if img is None or img.size == 0:
            return None

        # Candidate button positions in config
        button_rois = {
            0: "button_seat_0",
            1: "button_seat_1",
            2: "button_seat_2"
        }

        for seat_id, roi_name in button_rois.items():
            # Crop the button ROI
            # capture_coords_fn is a helper function to crop a specific ROI
            crop = capture_coords_fn(img, roi_name)
            if crop is None or crop.size == 0:
                continue

            # Convert to grayscale
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # The button is a bright white circle (gray > 230)
            white_pixels = np.sum(gray > 230)

            # If there is a high concentration of bright white pixels, it's the dealer button!
            if white_pixels > 80:
                return seat_id

        return None

    def detect_active_player(self, img: np.ndarray, capture_coords_fn) -> Optional[int]:
        """
        Detects which player seat is active by checking the presence of a timebank indicator.
        Returns the active seat index (0 for Hero, 1 for Player 1, 2 for Player 2) or None if none are active.
        """
        if img is None or img.size == 0:
            return None

        active_rois = {
            0: "hero_active",
            1: "player_1_active",
            2: "player_2_active"
        }

        for seat_id, roi_name in active_rois.items():
            crop = capture_coords_fn(img, roi_name)
            if crop is None or crop.size == 0:
                continue

            # Convert to HSV
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            # Create a mask for yellow timebank bar
            mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
            yellow_pixels = cv2.countNonZero(mask)

            # If there's a significant amount of yellow/orange pixels, that seat is active
            if yellow_pixels > 40:
                return seat_id

        return None
