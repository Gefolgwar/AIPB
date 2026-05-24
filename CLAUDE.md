# CLAUDE.md - Universal Poker Scanner

## Project Overview
This project is a hybrid, lightweight, and modular poker scanner program for Windows. It uses native OS APIs (Windows Graphics Capture) for robust window capturing, lightweight ONNX models for card rank recognition, fast HSV color analysis for card suits, PaddleOCR with limited vocabulary for numerical data, and OpenCV template matching for state tracking. The final state is broadcast via a local WebSocket server.

## Build and Run Commands

### Setup Environment
This is a Python-based project. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows Git Bash
```

### Install Dependencies
```bash
pip install opencv-python onnxruntime paddleocr websockets pywin32 numpy
```

### Running the Scanner
```bash
python src/main.py
```

### Running the Visual Debugger
```bash
python src/visual_debugger.py
```

## Testing Guidelines
* **No Automated Tests:** Per project design, no automated tests are implemented.
* **Manual Verification:** Verify features using the `visual_debugger.py` module to display the captured table with real-time bounding boxes, card ranks/suits, and OCR values.

## Coding Style & Conventions
* **Language:** Python 3.10+
* **Code Style:** PEP 8 compliance (4 spaces indentation, snake_case variable/function names, PascalCase class names).
* **Deep Modules:** Encapsulate functionality inside modules with clean interfaces (e.g., `WindowCoordinator`, `CardDetector`, `OcrEngine`).
* **Coordinates:** Use relative coordinates normalized between `0.0` and `1.0` in configuration files, translating them dynamically using the window's client rect dimensions.
* **Typing:** Use Python type hints (`from typing import ...`) for all function inputs and outputs.
* **Error Handling:** Log errors (such as missing window handles) gracefully without crashing the WebSocket server.
