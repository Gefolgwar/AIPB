import ctypes
import win32gui
import win32ui
import win32con
import numpy as np
import cv2
from typing import Dict, Tuple, List, Optional

class WindowCapture:
    def __init__(self, title_keyword: str):
        self.title_keyword = title_keyword
        self.hwnd = self.find_window(title_keyword)
        if self.hwnd:
            print(f"Successfully bound to window handle: {self.hwnd} (Title: {win32gui.GetWindowText(self.hwnd)})")
        else:
            print(f"Warning: No active window containing '{title_keyword}' was found.")

    @staticmethod
    def list_active_windows() -> List[Tuple[int, str]]:
        """Returns a list of all open window handles and titles."""
        windows = []
        def enum_handler(hwnd, extra):
            if win32gui.IsWindowVisible(hwnd):
                title = win32gui.GetWindowText(hwnd)
                if title:
                    windows.append((hwnd, title))
        win32gui.EnumWindows(enum_handler, None)
        return windows

    def find_window(self, keyword: str) -> Optional[int]:
        """Finds the first visible window containing the keyword in its title."""
        for hwnd, title in self.list_active_windows():
            if keyword.lower() in title.lower():
                return hwnd
        return None

    def get_client_size(self) -> Tuple[int, int]:
        """Returns the width and height of the window's client area."""
        if not self.hwnd or not win32gui.IsWindow(self.hwnd):
            return 0, 0
        left, top, right, bottom = win32gui.GetClientRect(self.hwnd)
        return right, bottom

    def capture(self, try_print_window: bool = True) -> Optional[np.ndarray]:
        """
        Captures the client area of the bound window.
        Uses PrintWindow with PW_RENDERFULLCONTENT (2) to support partially covered windows.
        Falls back to BitBlt if PrintWindow fails.
        """
        if not self.hwnd or not win32gui.IsWindow(self.hwnd):
            self.hwnd = self.find_window(self.title_keyword)
            if not self.hwnd:
                return None

        # Get client area size
        width, height = self.get_client_size()
        if width == 0 or height == 0:
            return None

        # Set up Device Contexts (DC)
        # GetDC gets the client area DC
        hwnd_dc = win32gui.GetDC(self.hwnd)
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()

        # Create compatible bitmap
        save_bitmap = win32ui.CreateBitmap()
        save_bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
        save_dc.SelectObject(save_bitmap)

        success = False
        if try_print_window:
            # PW_RENDERFULLCONTENT = 2, PW_CLIENTONLY = 1
            # 3 = PW_CLIENTONLY | PW_RENDERFULLCONTENT
            try:
                # PrintWindow captures the window's DWM buffer
                result = ctypes.windll.user32.PrintWindow(self.hwnd, save_dc.GetSafeHdc(), 3)
                if result != 0:
                    success = True
            except Exception as e:
                # Fallback to standard BitBlt if PrintWindow is not supported/errors
                success = False

        if not success:
            # Fallback to BitBlt (only captures visible screen area of window)
            try:
                save_dc.BitBlt((0, 0), (width, height), mfc_dc, (0, 0), win32con.SRCCOPY)
                success = True
            except Exception:
                success = False

        img = None
        if success:
            # Convert raw bitmap data into NumPy array
            bmp_bits = save_bitmap.GetBitmapBits(True)
            img = np.frombuffer(bmp_bits, dtype=np.uint8)
            img.shape = (height, width, 4)
            # Convert BGRA to BGR
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # CRITICAL: Clean up GDI objects to prevent memory leaks
        win32gui.DeleteObject(save_bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(self.hwnd, hwnd_dc)

        return img

    def crop_roi(self, img: np.ndarray, roi: Dict[str, float], target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Crops a region of interest based on relative (0.0 to 1.0) coordinates, optionally resizing it."""
        h, w = img.shape[:2]
        x1 = int(roi["x1"] * w)
        y1 = int(roi["y1"] * h)
        x2 = int(roi["x2"] * w)
        y2 = int(roi["y2"] * h)

        # Clamp bounds
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))

        crop = img[y1:y2, x1:x2]
        if target_size and crop.size > 0:
            crop = cv2.resize(crop, target_size)
        return crop
