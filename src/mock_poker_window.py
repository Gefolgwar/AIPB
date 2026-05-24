import cv2
import numpy as np
import time

def draw_card(img, x, y, w, h, rank, suit, deck_type="4color"):
    # Draw card body
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (180, 180, 180), 1)

    # Determine colors
    if deck_type == "4color":
        suit_colors = {
            "h": (0, 0, 220),      # Red for Hearts
            "d": (220, 100, 0),    # Blue for Diamonds
            "c": (0, 150, 0),      # Green for Clubs
            "s": (20, 20, 20)      # Black for Spades
        }
    else:
        suit_colors = {
            "h": (0, 0, 220),
            "d": (0, 0, 220),
            "c": (20, 20, 20),
            "s": (20, 20, 20)
        }

    color = suit_colors.get(suit.lower(), (0, 0, 0))

    # Draw rank text
    cv2.putText(img, rank, (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    # Draw suit shape
    cx = x + w // 2 + 5
    cy = y + h // 2 + 10
    r = 6

    if suit.lower() == "d":
        pts = np.array([
            [cx, cy - r - 2],
            [cx + r + 1, cy],
            [cx, cy + r + 2],
            [cx - r - 1, cy]
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)
    elif suit.lower() == "h":
        cv2.circle(img, (cx - r // 2 - 1, cy - r // 2), r // 2 + 1, color, -1)
        cv2.circle(img, (cx + r // 2 + 1, cy - r // 2), r // 2 + 1, color, -1)
        pts = np.array([
            [cx - r - 1, cy - r // 2],
            [cx + r + 1, cy - r // 2],
            [cx, cy + r + 2]
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)
    elif suit.lower() == "s":
        cv2.circle(img, (cx - r // 2 - 1, cy + r // 2), r // 2 + 1, color, -1)
        cv2.circle(img, (cx + r // 2 + 1, cy + r // 2), r // 2 + 1, color, -1)
        pts = np.array([
            [cx - r - 1, cy + r // 2],
            [cx + r + 1, cy + r // 2],
            [cx, cy - r - 2]
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.rectangle(img, (cx - 1, cy + r // 2), (cx + 1, cy + r + 1), color, -1)
    elif suit.lower() == "c":
        cv2.circle(img, (cx - r // 2 - 1, cy + r // 2), r // 2, color, -1)
        cv2.circle(img, (cx + r // 2 + 1, cy + r // 2), r // 2, color, -1)
        cv2.circle(img, (cx, cy - r // 2 - 1), r // 2, color, -1)
        cv2.fillPoly(img, [np.array([[cx - 2, cy + 2], [cx + 2, cy + 2], [cx, cy + r + 1]], dtype=np.int32)], color)

def main():
    width, height = 800, 600
    window_name = "Poker Table Simulator"
    cv2.namedWindow(window_name)

    states = [
        {
            "stage": "Pre-flop",
            "hero_cards": [("A", "h"), ("K", "d")],
            "community_cards": [],
            "pot": "$45",
            "bets": {
                "player_1": "$15",
                "player_2": "$30",
                "hero": "$0"
            },
            "stacks": {
                "player_1": "$985",
                "player_2": "$970",
                "hero": "$1000"
            },
            "button_seat": 2,
            "active_seat": 0  # Hero
        },
        {
            "stage": "Flop",
            "hero_cards": [("A", "h"), ("K", "d")],
            "community_cards": [("Q", "s"), ("J", "d"), ("2", "h")],
            "pot": "$90",
            "bets": {
                "player_1": "$0",
                "player_2": "$0",
                "hero": "$0"
            },
            "stacks": {
                "player_1": "$985",
                "player_2": "$970",
                "hero": "$1000"
            },
            "button_seat": 2,
            "active_seat": 2  # Player 2
        },
        {
            "stage": "Turn",
            "hero_cards": [("A", "h"), ("K", "d")],
            "community_cards": [("Q", "s"), ("J", "d"), ("2", "h"), ("T", "c")],
            "pot": "$290",
            "bets": {
                "player_1": "$100",
                "player_2": "$100",
                "hero": "$0"
            },
            "stacks": {
                "player_1": "$885",
                "player_2": "$870",
                "hero": "$1000"
            },
            "button_seat": 2,
            "active_seat": 1  # Player 1
        }
    ]

    current_state_idx = 0
    last_state_change = time.time()
    deck_type = "4color"

    print("Poker Table Simulator Running...")
    print("Press 's' to toggle deck type (2-color vs 4-color)")
    print("Press 'n' to manually switch game states")
    print("Press 'q' to exit")

    while True:
        # Auto cycle every 6 seconds
        if time.time() - last_state_change > 6.0:
            current_state_idx = (current_state_idx + 1) % len(states)
            last_state_change = time.time()

        state = states[current_state_idx]

        # Draw Table background (felt green)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:] = (35, 45, 30)  # Very dark green outer
        cv2.ellipse(canvas, (width // 2, height // 2), (320, 220), 0, 0, 360, (50, 95, 60), -1)
        cv2.ellipse(canvas, (width // 2, height // 2), (320, 220), 0, 0, 360, (30, 60, 40), 2)

        # Draw Stage Header
        cv2.putText(canvas, f"Stage: {state['stage']}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Deck: {deck_type}", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Draw Pot
        pot_text = f"POT: {state['pot']}"
        # Position matching config: pot_size {"x1": 0.45, "y1": 0.32, "x2": 0.55, "y2": 0.38} -> x: 360 to 440, y: 192 to 228
        cv2.rectangle(canvas, (360, 192), (440, 228), (40, 40, 40), -1)
        cv2.rectangle(canvas, (360, 192), (440, 228), (100, 100, 100), 1)
        cv2.putText(canvas, pot_text, (365, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw Community Cards
        # Position matching config: community_cards {"x1": 0.30, "y1": 0.40, "x2": 0.70, "y2": 0.55} -> x: 240 to 560, y: 240 to 330
        cc_y = 250
        card_w, card_h = 50, 70
        for i, (rank, suit) in enumerate(state["community_cards"]):
            cc_x = 260 + i * 60
            draw_card(canvas, cc_x, cc_y, card_w, card_h, rank, suit, deck_type)

        # Draw Hero Cards (Seat 0, Bottom)
        # Position matching config: hero_cards {"x1": 0.45, "y1": 0.70, "x2": 0.55, "y2": 0.85} -> x: 360 to 440, y: 420 to 510
        hero_x = 365
        hero_y = 425
        for i, (rank, suit) in enumerate(state["hero_cards"]):
            draw_card(canvas, hero_x + i * 30, hero_y, card_w, card_h, rank, suit, deck_type)

        # Hero Stack Info
        cv2.putText(canvas, f"Hero: {state['stacks']['hero']}", (365, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Player 1 (Left Seat)
        p1_active = state["active_seat"] == 1
        color_p1 = (0, 255, 0) if p1_active else (200, 200, 200)
        cv2.circle(canvas, (100, 300), 25, (80, 80, 80), -1)
        cv2.circle(canvas, (100, 300), 25, color_p1, 2)
        cv2.putText(canvas, "P1", (90, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, state["stacks"]["player_1"], (70, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        # Bet for Player 1 (Matches player_1_bet config {"x1": 0.25, "y1": 0.60, "x2": 0.35, "y2": 0.65} -> x: 200 to 280, y: 360 to 390)
        p1_bet = state["bets"]["player_1"]
        if p1_bet != "$0":
            cv2.rectangle(canvas, (200, 360), (280, 390), (30, 30, 30), -1)
            cv2.putText(canvas, p1_bet, (210, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 1, cv2.LINE_AA)

        # Player 2 (Right Seat)
        p2_active = state["active_seat"] == 2
        color_p2 = (0, 255, 0) if p2_active else (200, 200, 200)
        cv2.circle(canvas, (700, 300), 25, (80, 80, 80), -1)
        cv2.circle(canvas, (700, 300), 25, color_p2, 2)
        cv2.putText(canvas, "P2", (690, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, state["stacks"]["player_2"], (670, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        # Bet for Player 2 (Matches player_2_bet config {"x1": 0.65, "y1": 0.60, "x2": 0.75, "y2": 0.65} -> x: 520 to 600, y: 360 to 390)
        p2_bet = state["bets"]["player_2"]
        if p2_bet != "$0":
            cv2.rectangle(canvas, (520, 360), (600, 390), (30, 30, 30), -1)
            cv2.putText(canvas, p2_bet, (530, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 1, cv2.LINE_AA)

        # Draw Active Player Timebank indicator bar
        # Let's say if a seat is active, a yellow timebank bar is drawn below their stack
        if state["active_seat"] == 0:  # Hero
            cv2.rectangle(canvas, (350, 525), (450, 530), (0, 220, 220), -1)
        elif state["active_seat"] == 1:  # Player 1
            cv2.rectangle(canvas, (50, 355), (150, 360), (0, 220, 220), -1)
        elif state["active_seat"] == 2:  # Player 2
            cv2.rectangle(canvas, (650, 355), (750, 360), (0, 220, 220), -1)

        # Draw Dealer Button (a white disk with a black 'D')
        # Button positions: Seat 0 (bottom-right of hero), Seat 1 (right of P1), Seat 2 (left of P2)
        button_positions = {
            0: (460, 480),
            1: (150, 300),
            2: (650, 300)
        }
        bp = button_positions.get(state["button_seat"])
        if bp:
            cv2.circle(canvas, bp, 12, (255, 255, 255), -1)
            cv2.circle(canvas, bp, 12, (0, 0, 0), 1)
            cv2.putText(canvas, "D", (bp[0] - 5, bp[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        # Show frame
        cv2.imshow(window_name, canvas)

        # Key check
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            deck_type = "2color" if deck_type == "4color" else "4color"
            print(f"Deck type changed to {deck_type}")
        elif key == ord('n'):
            current_state_idx = (current_state_idx + 1) % len(states)
            last_state_change = time.time()
            print(f"Manually switched to stage: {states[current_state_idx]['stage']}")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
