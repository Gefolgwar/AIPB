import cv2
import numpy as np
from typing import Tuple, Optional

class CardSuitDetector:
    def __init__(self):
        # Define HSV color ranges for the 4-color and 2-color decks
        # Red (Hearts / Diamonds)
        self.red_lower1 = np.array([0, 70, 40])
        self.red_upper1 = np.array([10, 255, 255])
        self.red_lower2 = np.array([165, 70, 40])
        self.red_upper2 = np.array([180, 255, 255])

        # Blue (Diamonds in 4-color)
        self.blue_lower = np.array([95, 70, 40])
        self.blue_upper = np.array([140, 255, 255])

        # Green (Clubs in 4-color)
        self.green_lower = np.array([35, 70, 40])
        self.green_upper = np.array([85, 255, 255])

        # Black/Dark (Spades in 4-color, Spades/Clubs in 2-color)
        self.black_lower = np.array([0, 0, 0])
        self.black_upper = np.array([180, 255, 65])

    def detect(self, card_img: np.ndarray) -> str:
        """
        Detects the suit of a cropped card image.
        Returns: 'h' (Hearts), 'd' (Diamonds), 'c' (Clubs), 's' (Spades), or '?' if unknown.
        """
        if card_img is None or card_img.size == 0:
            return "?"

        h, w = card_img.shape[:2]

        # Extract the suit region of interest (bottom-right quadrant of the card image)
        suit_roi = card_img[int(h * 0.3):, int(w * 0.4):]
        if suit_roi.size == 0:
            return "?"

        # Convert to HSV color space
        hsv = cv2.cvtColor(suit_roi, cv2.COLOR_BGR2HSV)

        # Count matching pixels for each color
        mask_red1 = cv2.inRange(hsv, self.red_lower1, self.red_upper1)
        mask_red2 = cv2.inRange(hsv, self.red_lower2, self.red_upper2)
        mask_red = mask_red1 | mask_red2
        red_count = cv2.countNonZero(mask_red)

        mask_blue = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        blue_count = cv2.countNonZero(mask_blue)

        mask_green = cv2.inRange(hsv, self.green_lower, self.green_upper)
        green_count = cv2.countNonZero(mask_green)

        mask_black = cv2.inRange(hsv, self.black_lower, self.black_upper)
        black_count = cv2.countNonZero(mask_black)

        counts = {
            "red": red_count,
            "blue": blue_count,
            "green": green_count,
            "black": black_count
        }

        # Find the dominant color
        dominant_color = max(counts, key=counts.get)
        max_count = counts[dominant_color]

        # If too few pixels detected, it's probably not a valid card or unknown
        if max_count < 8:
            return "?"

        if dominant_color == "blue":
            return "d"  # Blue Diamond
        elif dominant_color == "green":
            return "c"  # Green Club
        elif dominant_color == "red":
            # Hearts or Diamonds
            # Find contours to distinguish between Heart and Diamond using geometry (extent)
            contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return "h"  # Fallback

            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            bbox = cv2.boundingRect(largest_contour)
            bw, bh = bbox[2], bbox[3]

            if bw * bh == 0:
                return "h"

            extent = area / (bw * bh)
            # A Diamond (♦) is a rhombus, extent is around ~0.50
            # A Heart (♥) is more full, extent is around ~0.60+
            if extent < 0.58:
                return "d"
            else:
                return "h"

        elif dominant_color == "black":
            # Spades or Clubs
            # Find contours to distinguish using geometry (extent)
            contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return "s"  # Fallback

            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            bbox = cv2.boundingRect(largest_contour)
            bw, bh = bbox[2], bbox[3]

            if bw * bh == 0:
                return "s"

            extent = area / (bw * bh)
            # A Spade (♠) has a pointed top and base, extent is around ~0.60+
            # A Club (♣) has three round lobes with gaps, extent is around ~0.45 - 0.52
            if extent < 0.55:
                return "c"
            else:
                return "s"

        return "?"
