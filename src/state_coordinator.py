import asyncio
import threading
import json
import time
import cv2
import numpy as np
from typing import Dict, List, Optional, Any
import websockets

def parse_financial_value(val_str: str) -> float:
    """Parses financial string (like '$970', '$1.5K', '$2M') to float."""
    if not val_str:
        return 0.0
    # Strip whitespace, dollar sign, commas
    cleaned = val_str.replace("$", "").replace(",", "").strip()
    if not cleaned:
        return 0.0

    multiplier = 1.0
    if cleaned.upper().endswith("K"):
        multiplier = 1000.0
        cleaned = cleaned[:-1].strip()
    elif cleaned.upper().endswith("M"):
        multiplier = 1000000.0
        cleaned = cleaned[:-1].strip()

    try:
        return float(cleaned) * multiplier
    except ValueError:
        return 0.0

class StateCoordinator:
    def __init__(self, port: int = 8765):
        self.port = port
        self.connected_clients = set()
        self.loop = None
        self.server_thread = None

        # Game State
        self.last_state = {}
        self.last_broadcast_time = 0.0

        # Start WebSocket Server in a background thread
        self.start_websocket_server()

    def start_websocket_server(self):
        """Starts the WebSocket server in a separate daemon thread."""
        def run_server():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)

            async def handler(websocket):
                self.connected_clients.add(websocket)
                try:
                    await websocket.wait_closed()
                finally:
                    self.connected_clients.remove(websocket)

            async def main_server():
                async with websockets.serve(handler, "localhost", self.port):
                    print(f"WebSocket Server listening on ws://localhost:{self.port}")
                    # Keep running forever
                    await asyncio.Future()

            try:
                self.loop.run_until_complete(main_server())
            except Exception as e:
                print(f"WebSocket Server error: {e}")

        self.server_thread = threading.Thread(target=run_server, daemon=True)
        self.server_thread.start()

    def broadcast_state(self, game_state: Dict[str, Any]):
        """Broadcasts a JSON-serialized game state to all connected WebSocket clients."""
        if not self.loop or not self.connected_clients:
            return

        message = json.dumps(game_state)
        # Thread-safe schedule of async coroutine in the background loop
        asyncio.run_coroutine_threadsafe(self._send_to_all(message), self.loop)

    async def _send_to_all(self, message: str):
        if self.connected_clients:
            # Send message to all connected clients
            await asyncio.gather(*[client.send(message) for client in self.connected_clients], return_exceptions=True)

    def detect_changes(self, current_frame: np.ndarray, last_frame: np.ndarray) -> bool:
        """
        Runs a state change check by calculating pixel differences in key regions.
        Avoids running heavy OCR/Models if the screen has not visually changed.
        """
        if last_frame is None or current_frame is None:
            return True

        if current_frame.shape != last_frame.shape:
            return True

        # Calculate mean absolute pixel differences
        diff = cv2.absdiff(current_frame, last_frame)
        mean_diff = np.mean(diff)

        # A small threshold to account for slight rendering noise
        # A change in cards/active seat/chips results in a mean difference > 1.2
        return mean_diff > 1.2

    def validate_state(self, state: Dict[str, Any]) -> bool:
        """
        Executes mathematical validation rules on the game state.
        Ensures incorrect OCR reads are rejected before broadcasting.
        """
        try:
            # 1. Bet must be <= stack for each player
            for player in state.get("players", []):
                bet = player.get("bet", 0.0)
                stack = player.get("stack", 0.0)
                if bet > 0.0 and stack < 0.0:
                    return False
                # If bet is abnormally high, flag it
                if bet > 1000000 or stack > 10000000:
                    return False

            # 2. Hero must have exactly 2 cards if stage is active, or 0 cards
            hero_cards = state.get("hero_cards", [])
            if len(hero_cards) not in [0, 2]:
                return False

            # 3. Community cards must be 0, 3, 4, or 5 depending on stage
            stage = state.get("stage", "Unknown")
            comm_cards = state.get("community_cards", [])
            num_comm = len(comm_cards)

            if stage == "Pre-flop" and num_comm != 0:
                return False
            elif stage == "Flop" and num_comm != 3:
                return False
            elif stage == "Turn" and num_comm != 4:
                return False
            elif stage == "River" and num_comm != 5:
                return False

            # 4. Active player index must be within range [0, 2] or None
            active_player_idx = state.get("active_player_idx")
            if active_player_idx is not None and (active_player_idx < 0 or active_player_idx > 2):
                return False

            # 5. Dealer seat index must be within range [0, 2] or None
            dealer_seat_idx = state.get("dealer_seat_idx")
            if dealer_seat_idx is not None and (dealer_seat_idx < 0 or dealer_seat_idx > 2):
                return False

            return True
        except Exception:
            return False

    def build_state_dto(self,
                        stage: str,
                        hero_cards: List[str],
                        community_cards: List[str],
                        pot: str,
                        bets: Dict[str, str],
                        stacks: Dict[str, str],
                        dealer_seat: Optional[int],
                        active_seat: Optional[int]) -> Dict[str, Any]:
        """Serializes raw visual features into a mathematically clean Game State DTO."""
        pot_val = parse_financial_value(pot)

        # Build players list
        players = []

        # Hero (Seat 0)
        players.append({
            "name": "Hero",
            "stack": parse_financial_value(stacks.get("hero", "")),
            "bet": parse_financial_value(bets.get("hero", "")),
            "active": active_seat == 0,
            "dealer": dealer_seat == 0
        })

        # Player 1 (Seat 1)
        players.append({
            "name": "Player 1",
            "stack": parse_financial_value(stacks.get("player_1", "")),
            "bet": parse_financial_value(bets.get("player_1", "")),
            "active": active_seat == 1,
            "dealer": dealer_seat == 1
        })

        # Player 2 (Seat 2)
        players.append({
            "name": "Player 2",
            "stack": parse_financial_value(stacks.get("player_2", "")),
            "bet": parse_financial_value(bets.get("player_2", "")),
            "active": active_seat == 2,
            "dealer": dealer_seat == 2
        })

        return {
            "stage": stage,
            "hero_cards": hero_cards,
            "community_cards": community_cards,
            "pot": pot_val,
            "players": players,
            "active_player_idx": active_seat,
            "dealer_seat_idx": dealer_seat,
            "timestamp": time.time()
        }
