from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageTk, ImageDraw
import tkinter as tk
from tkinter import ttk

from preprocessing import preprocess_canvas_image
from model import load_or_build_model, predict_topk


@dataclass
class Prediction:
    label: str
    prob: float


class SketchApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Real-time Sketch Recognition")

        # Configuration
        self.canvas_size: int = 600
        self.brush_width: int = 10
        self.stroke_color: str = "black"
        self.bg_color: str = "white"
        self.top_k: int = 3

        # Model and labels
        labels_path = os.path.join(os.path.dirname(__file__), "labels.txt")
        with open(labels_path, "r", encoding="utf-8") as f:
            self.labels: List[str] = [line.strip() for line in f if line.strip()]

        self.model_path = os.path.join(os.path.dirname(__file__), "models", "sketch_cnn.h5")
        self.model = load_or_build_model(
            model_path=self.model_path,
            input_shape=(64, 64, 1),
            num_classes=len(self.labels),
        )

        # Simple fixed UI layout
        self.root.geometry("950x700")
        self.root.resizable(False, False)
        
        # Main container
        main = ttk.Frame(root, padding=8)
        main.place(x=0, y=0, width=950, height=700)  # Fixed position

        # Left panel - Canvas area
        left = ttk.Frame(main)
        left.place(x=0, y=0, width=700, height=700)  # Fixed position and size

        # Canvas - fixed position and size
        self.canvas = tk.Canvas(left, width=600, height=600,
                               bg=self.bg_color, highlightthickness=1, highlightbackground="#999")
        self.canvas.place(x=50, y=20)  # Centered in left panel

        # Controls frame - fixed position below canvas
        controls = ttk.Frame(left)
        controls.place(x=50, y=630, width=600, height=40)

        self.clear_btn = ttk.Button(controls, text="Clear", command=self.clear_canvas)
        self.clear_btn.place(x=0, y=0, width=80, height=30)
        
        self.undo_btn = ttk.Button(controls, text="Undo", command=self.undo_last_stroke)
        self.undo_btn.place(x=90, y=0, width=80, height=30)
        
        self.brush_scale = ttk.Scale(controls, from_=4, to=24, orient="horizontal",
                                    command=self.on_brush_change)
        self.brush_scale.set(self.brush_width)
        self.brush_scale.place(x=180, y=5, width=420, height=20)

        # Right panel - Predictions (fixed position)
        right = ttk.Frame(main, width=250, height=700)
        right.place(x=700, y=0)

        # Prediction display
        ttk.Label(right, text="Top predictions:", font=("TkDefaultFont", 12, "bold")).place(x=20, y=20)
        self.pred_vars = [tk.StringVar(value="-") for _ in range(self.top_k)]
        for i in range(self.top_k):
            ttk.Label(right, textvariable=self.pred_vars[i], font=("TkDefaultFont", 11)).place(x=20, y=60 + i*30)

        # Model status line
        weights_path = self.model_path.replace('.h5', '.weights.h5')
        status_text = "Weights: Loaded" if os.path.exists(weights_path) or os.path.exists(self.model_path) else "Weights: Untrained"
        self.model_status_var = tk.StringVar(value=status_text)
        ttk.Label(right, textvariable=self.model_status_var, foreground="#555").place(x=20, y=200)

        # Bind drawing events
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_draw)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        # Internal state for drawing/undo and offscreen rendering
        # Store canvas item ids per stroke for full-stroke undo
        self.stroke_item_ids: List[List[int]] = []
        self.current_stroke_item_ids: List[int] = []

        # Store vector strokes for offscreen rendering
        # Each stroke: {"points": [(x,y), ...], "width": int}
        self.strokes_data: List[dict] = []
        self.current_stroke_data: dict | None = None
        self.is_drawing = False
        self.last_pos: Tuple[int, int] | None = None

    def on_brush_change(self, value: str):
        try:
            self.brush_width = int(float(value))
        except Exception:
            pass

    def on_press(self, event: tk.Event):
        self.is_drawing = True
        self.last_pos = (event.x, event.y)
        self.current_stroke_item_ids = []
        self.current_stroke_data = {"points": [(event.x, event.y)], "width": self.brush_width}

    def on_draw(self, event: tk.Event):
        if not self.is_drawing or self.last_pos is None:
            return
        x0, y0 = self.last_pos
        x1, y1 = event.x, event.y
        # Draw a smooth line segment
        seg_id = self.canvas.create_line(
            x0,
            y0,
            x1,
            y1,
            fill=self.stroke_color,
            width=self.brush_width,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self.current_stroke_item_ids.append(seg_id)
        # Append to current stroke data
        if self.current_stroke_data is not None:
            self.current_stroke_data["points"].append((x1, y1))
        self.last_pos = (x1, y1)
        self.update_prediction()

    def on_release(self, event: tk.Event):
        if not self.is_drawing:
            return
        self.is_drawing = False
        # Commit the current stroke
        if self.current_stroke_item_ids:
            self.stroke_item_ids.append(self.current_stroke_item_ids[:])
        self.current_stroke_item_ids = []
        if self.current_stroke_data is not None and len(self.current_stroke_data.get("points", [])) >= 1:
            self.strokes_data.append(self.current_stroke_data)
        self.current_stroke_data = None
        self.last_pos = None
        self.update_prediction()

    def clear_canvas(self):
        self.canvas.delete("all")
        self.stroke_item_ids.clear()
        self.current_stroke_item_ids = []
        self.strokes_data.clear()
        self.current_stroke_data = None

        #Clear the prediction display
        for i in range(self.top_k):
            self.pred_vars[i].set("-")
    
        self.update_prediction()

    def undo_last_stroke(self):
        if not self.stroke_item_ids:
            return
        last_ids = self.stroke_item_ids.pop()
        # Remove all canvas items that belong to the last stroke
        for item_id in last_ids:
            self.canvas.delete(item_id)
        if self.strokes_data:
            self.strokes_data.pop()
        self.update_prediction()

    def _get_offscreen_pil(self) -> Image.Image:
        # Render the vector strokes to an offscreen grayscale image (white background, black strokes)
        img = Image.new("L", (self.canvas_size, self.canvas_size), color=255)
        draw = ImageDraw.Draw(img)

        def draw_stroke(points: List[Tuple[int, int]], width: int) -> None:
            if not points:
                return
            if len(points) == 1:
                x, y = points[0]
                r = max(1, width // 2)
                draw.ellipse((x - r, y - r, x + r, y + r), fill=0)
                return
            # Draw polyline; Pillow's line is not anti-aliased but adequate for sketches
            draw.line(points, fill=0, width=width)

        for s in self.strokes_data:
            draw_stroke(s.get("points", []), int(s.get("width", self.brush_width)))

        if self.current_stroke_data is not None:
            draw_stroke(self.current_stroke_data.get("points", []), int(self.current_stroke_data.get("width", self.brush_width)))

        # keep grayscale
        return img

    def update_prediction(self):
        try:
            pil_img = self._get_offscreen_pil()
            # Debug: Save what the model actually sees
            pil_img.save("debug_sketch.png")
            batch = preprocess_canvas_image(pil_img, target_size=(64, 64))
            topk = predict_topk(self.model, batch, self.labels, k=self.top_k)
            for i, (label, prob) in enumerate(topk):
                self.pred_vars[i].set(f"{i+1}. {label}: {prob*100:.1f}%")
            # Clear remaining lines if fewer than k
            for j in range(len(topk), self.top_k):
                self.pred_vars[j].set("-")
        except Exception as e:
            # Show minimal feedback in UI; in a real app, add logging.
            self.pred_vars[0].set(f"Error: {type(e).__name__}")


if __name__ == "__main__":
    root = tk.Tk()
    app = SketchApp(root)
    root.mainloop()
