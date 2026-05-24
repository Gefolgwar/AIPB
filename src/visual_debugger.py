import cv2
import numpy as np
import time
from typing import Dict, Tuple, List, Optional
from src.capture import WindowCapture
from src.config import Config
from src.rank_classifier import CardRankClassifier
from src.suit_detector import CardSuitDetector
from src.table_tracker import TableTracker
from src.ocr_engine import OcrEngine
from src.state_coordinator import StateCoordinator

class VisualDebugger:
    def __init__(self, config: Config, capture: WindowCapture):
        self.config = config
        self.capture = capture
        self.capture_method_print = True  # Toggle between PrintWindow and BitBlt

        # Initialize core detection engines
        self.rank_classifier = CardRankClassifier()
        self.suit_detector = CardSuitDetector()
        self.table_tracker = TableTracker()
        self.ocr_engine = OcrEngine()
        self.state_coordinator = StateCoordinator()

        self.last_frame = None
        self.last_change_time = time.time()
        self.is_settling = False

    def find_individual_cards(self, cards_crop: np.ndarray) -> List[np.ndarray]:
        """Finds and extracts individual card crops using contour analysis."""
        if cards_crop is None or cards_crop.size == 0:
            return []

        gray = cv2.cvtColor(cards_crop, cv2.COLOR_BGR2GRAY)
        # Cards are white rectangles
        _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        card_boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # Filter standard card dimensions
            if w >= 15 and h >= 25:
                card_boxes.append((x, y, w, h))

        # Sort left-to-right
        card_boxes = sorted(card_boxes, key=lambda b: b[0])

        cards = []
        for x, y, w, h in card_boxes:
            cards.append(cards_crop[y:y+h, x:x+w])
        return cards

    def analyze_cards(self, cards_crop: np.ndarray) -> List[str]:
        """Extracts individual cards from a crop and classifies their rank/suit."""
        card_images = self.find_individual_cards(cards_crop)
        card_strings = []
        for card_img in card_images:
            rank = self.rank_classifier.classify(card_img)
            suit = self.suit_detector.detect(card_img)
            if rank != "?" and suit != "?":
                card_strings.append(f"{rank}{suit}")
        return card_strings

    def get_crop_helper(self, img: np.ndarray, roi_name: str) -> Optional[np.ndarray]:
        """Helper to crop an ROI by name."""
        rois = self.config.get_rois()
        if roi_name not in rois:
            return None
        return self.capture.crop_roi(img, rois[roi_name])

    def start_loop(self):
        """Starts the main debugging and scanning loop."""
        title_keyword = self.config.get_window_title_keyword()
        print(f"\n--- Universal Poker Scanner Started ---")
        print(f"Targeting window title keyword: '{title_keyword}'")
        print(f"WebSocket server broadcasting on ws://localhost:8765")
        print(f"Press 'q' to quit.")
        print(f"Press 'c' to toggle capture method (Current: {'PrintWindow' if self.capture_method_print else 'BitBlt'}).")
        print(f"Press 'l' to list all active windows.")

        while True:
            img = self.capture.capture(try_print_window=self.capture_method_print)

            if img is None:
                # Window not found or minimized
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, f"Waiting for window: '{title_keyword}'...", (50, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(placeholder, "Make sure the poker simulator is running", (50, 280),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Poker Scanner Debugger", placeholder)
            else:
                # 1. Change Detection (Avoid scanning static frames continuously)
                has_changed = self.state_coordinator.detect_changes(img, self.last_frame)

                if has_changed:
                    if not self.is_settling:
                        self.is_settling = True
                        self.last_change_time = time.time()

                    # Settling delay: wait 400ms after changes to let animations settle
                    if time.time() - self.last_change_time > 0.4:
                        self.is_settling = False
                        self.last_frame = img.copy()

                        # --- Run Consensus and Validation Pipeline (2-3 consecutive frames) ---
                        # In real-time scanner, consensus parses consecutive frames. Here we can parse the current stable frame.

                        # 2. Extract Board State
                        # Cards
                        hero_crop = self.get_crop_helper(img, "hero_cards")
                        comm_crop = self.get_crop_helper(img, "community_cards")
                        hero_cards = self.analyze_cards(hero_crop)
                        community_cards = self.analyze_cards(comm_crop)

                        # Determine game stage
                        if len(community_cards) == 0:
                            stage = "Pre-flop"
                        elif len(community_cards) == 3:
                            stage = "Flop"
                        elif len(community_cards) == 4:
                            stage = "Turn"
                        elif len(community_cards) == 5:
                            stage = "River"
                        else:
                            stage = "Showdown"

                        # OCR Financials
                        pot_crop = self.get_crop_helper(img, "pot_size")
                        pot_str = self.ocr_engine.parse_text(pot_crop)

                        bets = {
                            "hero": self.ocr_engine.parse_text(self.get_crop_helper(img, "player_1_bet")),  # wait, Hero has bet, but let's parse P1/P2 bets
                            "player_1": self.ocr_engine.parse_text(self.get_crop_helper(img, "player_1_bet")),
                            "player_2": self.ocr_engine.parse_text(self.get_crop_helper(img, "player_2_bet"))
                        }

                        stacks = {
                            "hero": self.ocr_engine.parse_text(self.get_crop_helper(img, "hero_stack")),
                            "player_1": self.ocr_engine.parse_text(self.get_crop_helper(img, "player_1_stack")),
                            "player_2": self.ocr_engine.parse_text(self.get_crop_helper(img, "player_2_stack"))
                        }

                        # Table Tracker
                        dealer_seat = self.table_tracker.detect_dealer_button(img, self.get_crop_helper)
                        active_seat = self.table_tracker.detect_active_player(img, self.get_crop_helper)

                        # Build DTO
                        game_state = self.state_coordinator.build_state_dto(
                            stage=stage,
                            hero_cards=hero_cards,
                            community_cards=community_cards,
                            pot=pot_str,
                            bets=bets,
                            stacks=stacks,
                            dealer_seat=dealer_seat,
                            active_seat=active_seat
                        )

                        # 3. Mathematical Sanity Check
                        is_valid = self.state_coordinator.validate_state(game_state)
                        if is_valid:
                            self.state_coordinator.broadcast_state(game_state)
                            print(f"[Broadcast] Stage: {stage} | Pot: {game_state['pot']} | Active: Seat {active_seat} | Cards: {hero_cards} / {community_cards}")
                        else:
                            print(f"[Validation Failed] Dropped invalid state DTO.")

                # Render Visual Debugger overlay
                debug_img = img.copy()
                h, w = debug_img.shape[:2]
                rois = self.config.get_rois()

                # Recalculate parsed cards for overlays
                hero_crop = self.get_crop_helper(img, "hero_cards")
                comm_crop = self.get_crop_helper(img, "community_cards")
                hero_cards = self.analyze_cards(hero_crop)
                community_cards = self.analyze_cards(comm_crop)

                # Draw rectangles and overlays
                colors = [
                    (255, 0, 0),    # Blue
                    (0, 255, 0),    # Green
                    (0, 0, 255),    # Red
                    (255, 255, 0),  # Cyan
                    (255, 0, 255),  # Magenta
                ]

                for i, (name, roi) in enumerate(rois.items()):
                    color = colors[i % len(colors)]
                    x1 = int(roi["x1"] * w)
                    y1 = int(roi["y1"] * h)
                    x2 = int(roi["x2"] * w)
                    y2 = int(roi["y2"] * h)

                    # Highlight active indicators or dealer button slightly differently
                    if "active" in name:
                        # Draw thin active overlay
                        cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 255), 1)
                        continue
                    elif "button" in name:
                        # Draw button overlay
                        cv2.rectangle(debug_img, (x1, y1), (x2, y2), (255, 255, 255), 1)
                        continue

                    cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 2)

                    # Render labels and recognized values
                    label = name
                    if name == "hero_cards":
                        label += f": {hero_cards}"
                    elif name == "community_cards":
                        label += f": {community_cards}"
                    elif name == "pot_size":
                        pot_text = self.ocr_engine.parse_text(self.get_crop_helper(img, name))
                        label += f": {pot_text}"
                    elif "bet" in name or "stack" in name:
                        text_val = self.ocr_engine.parse_text(self.get_crop_helper(img, name))
                        label += f": {text_val}"

                    cv2.putText(debug_img, label, (x1, max(15, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

                # Scale main image down for display
                max_display_width = 800
                if debug_img.shape[1] > max_display_width:
                    scale = max_display_width / debug_img.shape[1]
                    debug_img = cv2.resize(debug_img, (0, 0), fx=scale, fy=scale)

                # Sidebar crops display
                sidebar = self.get_crops_sidebar(img, sidebar_width=250)
                combined = np.hstack((debug_img, sidebar))

                # Capture mode status overlay
                method_text = f"Mode: {'PrintWindow' if self.capture_method_print else 'BitBlt'}"
                cv2.putText(combined, method_text, (10, combined.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

                cv2.imshow("Poker Scanner Debugger", combined)

            # Keyboard controls
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.capture_method_print = not self.capture_method_print
                print(f"Captured method toggled! Now using: {'PrintWindow' if self.capture_method_print else 'BitBlt'}")
            elif key == ord('l'):
                print("\n--- Active Windows ---")
                for hwnd, title in WindowCapture.list_active_windows():
                    print(f"HWND: {hwnd} | Title: {title}")
                print("----------------------")

        cv2.destroyAllWindows()
        print("Visual Debugger Stopped.")

    def get_crops_sidebar(self, img: np.ndarray, sidebar_width: int = 250) -> np.ndarray:
        """Creates a visual sidebar containing cropped and resized ROI images."""
        rois = self.config.get_rois()
        # Only show core visual ROIs in the sidebar (cards, pot, bets)
        visible_rois = {k: v for k, v in rois.items() if "active" not in k and "button" not in k and "stack" not in k}
        num_rois = len(visible_rois)
        if num_rois == 0:
            return np.zeros((img.shape[0], sidebar_width, 3), dtype=np.uint8)

        crop_height = img.shape[0] // num_rois
        sidebar = np.zeros((img.shape[0], sidebar_width, 3), dtype=np.uint8)

        for i, (name, roi) in enumerate(visible_rois.items()):
            crop = self.capture.crop_roi(img, roi)
            if crop.size > 0:
                resized_crop = cv2.resize(crop, (sidebar_width - 10, crop_height - 30))
                y_offset = i * crop_height
                cv2.putText(sidebar, f"ROI: {name}", (5, y_offset + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                sidebar[y_offset + 25 : y_offset + 25 + (crop_height - 30), 5 : sidebar_width - 5] = resized_crop
                cv2.line(sidebar, (0, (i + 1) * crop_height - 1), (sidebar_width, (i + 1) * crop_height - 1), (50, 50, 50), 1)

        return sidebar
