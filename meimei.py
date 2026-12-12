import logging
import tkinter as tk
# hsemotion-onnx imports urllib but uses urllib.request to download its weights.
import urllib.request
from collections import deque
from pathlib import Path

try:
	from PIL import Image, ImageTk
except ImportError:
	Image = None
	ImageTk = None

try:
	import cv2
except ImportError:
	cv2 = None

try:
	from deepface import DeepFace
except ImportError:
	DeepFace = None

try:
	from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
except ImportError:
	HSEmotionRecognizer = None


IMAGE_DIR = Path(__file__).parent / "images"
HSEMOTION_LABELS = (
	"Angry",
	"Contempt",
	"Disgusted",
	"Fearful",
	"Happy",
	"Neutral",
	"Sad",
	"Surprised",
)
IMAGE_FILES = {
	"Happy": ("happy.png", "happy.jpg", "happy.jpeg"),
	"Sad": ("sad.png", "sad.jpg", "sad.jpeg"),
	"Surprised": ("surprised.png", "surprised.jpg", "surprised.jpeg"),
	"Angry": ("angry.png", "angry.jpg", "angry.jpeg"),
	"Fearful": ("fearful.png", "fearful.jpg", "fearful.jpeg"),
	"Disgusted": ("disgusted.png", "disgusted.jpg", "disgusted.jpeg"),
	"Contempt": ("contempt.png", "contempt.jpg", "contempt.jpeg"),
	"Neutral": ("neutral.png", "neutral.jpg", "neutral.jpeg"),
}


EXPRESSIONS = {
	"Happy": ("A cheerful meimei", "#ffd166", "#ef476f"),
	"Sad": ("A comforting meimei", "#9ad1d4", "#3c6e71"),
	"Surprised": ("A shocked meimei", "#f4a261", "#264653"),
	"Angry": ("A grumpy meimei", "#e76f51", "#6d1a36"),
	"Fearful": ("A nervous meimei", "#bde0fe", "#3a506b"),
	"Disgusted": ("A unimpressed meimei", "#b7d89c", "#386641"),
	"Contempt": ("A smug meimei", "#d9c2a7", "#754c24"),
	"Neutral": ("A sleepy meimei", "#cdb4db", "#5a189a"),
}


class MeimeiReactionApp:
	def __init__(self, root):
		self.root = root
		self.root.title("MoodMirror: Meimei Reactions")
		self.root.configure(bg="#0b1020")
		self.root.attributes("-fullscreen", True)
		self.root.bind("<Escape>", lambda event: self.close())
		self.camera = None
		self.camera_running = False
		self.camera_frame = None
		self.face_detector = None
		self.smile_detector = None
		self.deepface = DeepFace
		self.emotion_model = None
		self.emotion_model_attempted = False
		self.detection_warning = (
			"HSEmotion unavailable; using DeepFace fallback"
			if HSEmotionRecognizer is None and self.deepface is not None
			else "Emotion models unavailable; install requirements.txt"
			if HSEmotionRecognizer is None
			else None
		)
		self.expression_history = deque(maxlen=2)
		self.last_expression = "Happy"
		self.last_confidence = 0
		if cv2 is not None:
			cascade_dirs = []
			if hasattr(cv2, "data") and getattr(cv2.data, "haarcascades", None):
				cascade_dirs.append(Path(cv2.data.haarcascades))
			cv2_dir = Path(cv2.__file__).resolve().parent if getattr(cv2, "__file__", None) else None
			if cv2_dir is not None:
				cascade_dirs.extend([
					cv2_dir / "data" / "haarcascades",
					cv2_dir.parent / "share" / "opencv4" / "haarcascades",
				])
			seen = set()
			for cascade_dir in cascade_dirs:
				if not isinstance(cascade_dir, Path):
					continue
				if not cascade_dir.exists() or not cascade_dir.is_dir():
					continue
				canonical = str(cascade_dir.resolve())
				if canonical in seen:
					continue
				seen.add(canonical)
				face_path = cascade_dir / "haarcascade_frontalface_default.xml"
				smile_path = cascade_dir / "haarcascade_smile.xml"
				if face_path.exists():
					self.face_detector = cv2.CascadeClassifier(str(face_path))
				if smile_path.exists():
					self.smile_detector = cv2.CascadeClassifier(str(smile_path))
				if self.face_detector is not None and not self.face_detector.empty():
					break
			if self.face_detector is not None and self.face_detector.empty():
				self.face_detector = None
			if self.smile_detector is not None and self.smile_detector.empty():
				self.smile_detector = None
		if self.deepface is None:
			self.deepface = None
		root.protocol("WM_DELETE_WINDOW", self.close)

		self.camera_stage = tk.Frame(root, bg="#20232a")
		self.camera_stage.place(relx=0, rely=0, relwidth=1, relheight=1)
		self.camera_view = tk.Label(self.camera_stage, text="Webcam is off", bg="#20232a", fg="white")
		self.camera_view.place(relx=0, rely=0, relwidth=1, relheight=1)

		camera_controls = tk.Frame(
			self.camera_stage, bg="#0b1020", padx=8, pady=7
		)
		camera_controls.place(relx=0.5, y=16, anchor="n")
		tk.Button(
			camera_controls,
			text="Start webcam",
			command=self.start_camera,
			font=("Segoe UI", 10, "bold"),
			bg="#ff6b5f",
			fg="white",
			activebackground="#ff857b",
			relief="flat",
			padx=12,
			pady=5,
		).pack(side="left", padx=4)
		tk.Button(
			camera_controls,
			text="Stop webcam",
			command=self.stop_camera,
			font=("Segoe UI", 10, "bold"),
			bg="#26304a",
			fg="white",
			activebackground="#36425f",
			relief="flat",
			padx=12,
			pady=5,
		).pack(side="left", padx=4)
		self.status_overlay = tk.Label(
			self.camera_stage,
			text="Ready",
			font=("Segoe UI", 11, "bold"),
			bg="#0b1020",
			fg="#f5f7ff",
			padx=12,
			pady=8,
			highlightthickness=1,
			highlightbackground="#33415f",
		)
		self.status_overlay.place(x=14, y=14)
		self.cat_overlay = tk.Label(
			self.camera_stage,
			bg="#0b1020",
			padx=8,
			pady=8,
			highlightthickness=1,
			highlightbackground="#33415f",
		)
		self.cat_overlay.place(relx=0.98, rely=0.98, anchor="se")

		self.expression = tk.StringVar(value="Happy")
		self.result = self.status_overlay
		self.canvas = tk.Canvas(
			self.camera_stage, width=320, height=260, bg="white", highlightthickness=0
		)
		self.cat_image = None
		self.show_reaction("Happy")

	def show_reaction(self, expression):
		description, fur, accent = EXPRESSIONS.get(expression, EXPRESSIONS["Neutral"])
		self.expression.set(expression)
		self.result.configure(
			text=f"{expression}  |  preview"
		)
		if not self.show_image(expression):
			self.draw_cat(fur, accent, expression)

	def _smooth_expression(self, expression, confidence):
		self.expression_history.append((expression, confidence))
		if len(self.expression_history) < 2:
			self.last_expression = expression
			self.last_confidence = confidence
			return expression, confidence

		previous_expression, previous_confidence = self.expression_history[0]
		if expression != previous_expression:
			return self.last_expression, self.last_confidence

		self.last_expression = expression
		self.last_confidence = round((previous_confidence + confidence) / 2)
		return self.last_expression, self.last_confidence

	def start_camera(self):
		if cv2 is None or Image is None:
			self.camera_view.configure(text="Install opencv-python and Pillow first")
			return
		if self.camera_running:
			return
		self.camera = cv2.VideoCapture(0)
		if not self.camera.isOpened():
			self.camera.release()
			self.camera = None
			self.camera_view.configure(text="Could not open the webcam")
			return
		self.camera_running = True
		self.status_overlay.configure(text="Looking...")
		self.update_camera()

	def stop_camera(self):
		self.camera_running = False
		if self.camera is not None:
			self.camera.release()
			self.camera = None
		self.camera_view.configure(image="", text="Webcam is off")
		self.status_overlay.configure(text="Ready")

	def update_camera(self):
		if not self.camera_running or self.camera is None:
			return
		ok, frame = self.camera.read()
		if not ok:
			self.camera_view.configure(text="Could not read from the webcam")
			self.stop_camera()
			return
		expression, confidence = self.detect_expression(frame)
		expression, confidence = self._smooth_expression(expression, confidence)
		self.show_reaction(expression)
		result_text = f"{expression}  |  {confidence}% confidence"
		if self.detection_warning:
			result_text += f"  |  {self.detection_warning}"
		self.result.configure(text=result_text)
		frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		image = Image.fromarray(frame)
		camera_width = max(self.camera_stage.winfo_width(), 640)
		camera_height = max(self.camera_stage.winfo_height(), 480)
		image = image.resize((camera_width, camera_height))
		self.camera_frame = ImageTk.PhotoImage(image)
		self.camera_view.configure(image=self.camera_frame, text="")
		self.root.after(40, self.update_camera)

	def detect_expression(self, frame):
		if HSEmotionRecognizer is not None and cv2 is not None and self.face_detector is not None:
			gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
			faces = self.face_detector.detectMultiScale(
				gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40)
			)
			if len(faces) == 0:
				return "Neutral", 20

			x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
			padding_x = int(width * 0.12)
			padding_y = int(height * 0.12)
			left = max(0, x - padding_x)
			top = max(0, y - padding_y)
			right = min(frame.shape[1], x + width + padding_x)
			bottom = min(frame.shape[0], y + height + padding_y)
			face_rgb = cv2.cvtColor(
				frame[top:bottom, left:right], cv2.COLOR_BGR2RGB
			)

			try:
				if not self.emotion_model_attempted:
					self.emotion_model_attempted = True
					self.emotion_model = HSEmotionRecognizer(model_name="enet_b2_8")
				if self.emotion_model is not None:
					_, scores = self.emotion_model.predict_emotions(face_rgb, logits=False)
					score_values = [float(score) for score in scores]
					if len(score_values) != len(HSEMOTION_LABELS):
						raise ValueError("HSEmotion returned an unexpected number of scores")
					best_index = max(
						range(len(score_values)), key=score_values.__getitem__
					)
					return (
						HSEMOTION_LABELS[best_index],
						round(score_values[best_index] * 100),
					)
			except Exception as exc:
				if self.detection_warning is None:
					logging.exception("HSEmotion analysis failed")
					self.detection_warning = (
						f"HSEmotion error ({type(exc).__name__}); using DeepFace fallback"
					)

		if self.deepface is not None:
			try:
				analysis = self.deepface.analyze(
					frame,
					actions=["emotion"],
					detector_backend="opencv",
					enforce_detection=False,
					silent=True,
				)
				result = analysis[0] if isinstance(analysis, list) else analysis
				if not isinstance(result, dict):
					raise TypeError("DeepFace returned an unexpected result format")
				emotion_names = {
					"happy": "Happy",
					"sad": "Sad",
					"angry": "Angry",
					"surprise": "Surprised",
					"fear": "Fearful",
					"disgust": "Disgusted",
					"neutral": "Neutral",
				}
				scores = result.get("emotion", {})
				best_emotion = result.get("dominant_emotion", "neutral")
				expression = emotion_names.get(best_emotion, "Neutral")
				confidence = round(float(scores.get(best_emotion, 0)))
				if confidence < 25 and expression == "Neutral":
					confidence = 25
				return expression, confidence
			except Exception as exc:
				if self.detection_warning is None:
					logging.exception("DeepFace emotion analysis failed")
					self.detection_warning = (
						f"Emotion model error ({type(exc).__name__}); check terminal"
					)

		if cv2 is None or self.face_detector is None:
			return "Neutral", 0

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))
		if len(faces) == 0:
			return "Neutral", 20

		best_face = None
		best_area = 0
		for x, y, width, height in faces:
			area = width * height
			if area > best_area:
				best_area = area
				best_face = (x, y, width, height)
		if best_face is None:
			return "Neutral", 20

		x, y, width, height = best_face
		face_region = gray[max(0, y + height // 4):y + height, x:x + width]
		if self.smile_detector is not None:
			smiles = self.smile_detector.detectMultiScale(face_region, scaleFactor=1.7, minNeighbors=18, minSize=(10, 10))
			if len(smiles) > 0:
				return "Happy", min(98, 72 + len(smiles) * 8)

		return "Neutral", 20

	def close(self):
		self.stop_camera()
		self.root.destroy()

	def show_image(self, expression):
		if Image is None:
			return False

		image_path = next(
			(IMAGE_DIR / filename for filename in IMAGE_FILES[expression]
			 if (IMAGE_DIR / filename).exists()),
			None,
		)
		if image_path is None:
			return False

		image = Image.open(image_path).convert("RGB")
		image.thumbnail((310, 250))
		self.cat_image = ImageTk.PhotoImage(image)
		self.canvas.place_forget()
		self.cat_overlay.configure(image=self.cat_image)
		self.cat_overlay.place(relx=0.98, rely=0.98, anchor="se")
		return True

	def draw_cat(self, fur, accent, expression):
		self.cat_overlay.place_forget()
		self.canvas.place(relx=0.98, rely=0.98, anchor="se")
		self.canvas.delete("all")
		self.canvas.create_oval(50, 35, 270, 245, fill=fur, outline=accent, width=4)
		self.canvas.create_polygon(70, 80, 70, 15, 120, 55, fill=fur, outline=accent)
		self.canvas.create_polygon(200, 55, 250, 15, 250, 80, fill=fur, outline=accent)
		self.canvas.create_oval(105, 100, 125, 125, fill=accent, outline=accent)
		self.canvas.create_oval(195, 100, 215, 125, fill=accent, outline=accent)
		self.canvas.create_oval(145, 130, 165, 145, fill=accent, outline=accent)
		if expression == "Contempt":
			self.canvas.create_line(
				132, 160, 154, 160, 184, 150, smooth=True, fill=accent, width=3
			)
		else:
			mouth_y = 112 if expression == "Happy" else 106 if expression == "Sad" else 112
			self.canvas.create_arc(130, mouth_y + 30, 180, 180, start=180, extent=180, outline=accent, width=3)
		self.canvas.create_text(160, 225, text=expression.lower(), fill=accent, font=("Arial", 12, "bold"))


if __name__ == "__main__":
	window = tk.Tk()
	MeimeiReactionApp(window)
	window.mainloop()
