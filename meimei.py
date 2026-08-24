import tkinter as tk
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


IMAGE_DIR = Path(__file__).parent / "images"
IMAGE_FILES = {
	"Happy": ("happy.png", "happy.jpg", "happy.jpeg"),
	"Sad": ("sad.png", "sad.jpg", "sad.jpeg"),
	"Surprised": ("surprised.png", "surprised.jpg", "surprised.jpeg"),
	"Angry": ("angry.png", "angry.jpg", "angry.jpeg"),
	"Fearful": ("fearful.png", "fearful.jpg", "fearful.jpeg"),
	"Disgusted": ("disgusted.png", "disgusted.jpg", "disgusted.jpeg"),
	"Neutral": ("neutral.png", "neutral.jpg", "neutral.jpeg"),
}


EXPRESSIONS = {
	"Happy": ("A cheerful meimei", "#ffd166", "#ef476f"),
	"Sad": ("A comforting meimei", "#9ad1d4", "#3c6e71"),
	"Surprised": ("A shocked meimei", "#f4a261", "#264653"),
	"Angry": ("A grumpy meimei", "#e76f51", "#6d1a36"),
	"Fearful": ("A nervous meimei", "#bde0fe", "#3a506b"),
	"Disgusted": ("A unimpressed meimei", "#b7d89c", "#386641"),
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
		if cv2 is not None:
			cascade_dir = Path(cv2.data.haarcascades)
			self.face_detector = cv2.CascadeClassifier(
				str(cascade_dir / "haarcascade_frontalface_default.xml")
			)
			self.smile_detector = cv2.CascadeClassifier(
				str(cascade_dir / "haarcascade_smile.xml")
			)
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
		description, fur, accent = EXPRESSIONS[expression]
		self.expression.set(expression)
		self.result.configure(
			text=f"{expression}  |  preview"
		)
		if not self.show_image(expression):
			self.draw_cat(fur, accent, expression)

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
		self.show_reaction(expression)
		self.result.configure(
			text=f"{expression}  |  {confidence}% confidence"
		)
		frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		image = Image.fromarray(frame)
		camera_width = max(self.camera_stage.winfo_width(), 640)
		camera_height = max(self.camera_stage.winfo_height(), 480)
		image = image.resize((camera_width, camera_height))
		self.camera_frame = ImageTk.PhotoImage(image)
		self.camera_view.configure(image=self.camera_frame, text="")
		self.root.after(40, self.update_camera)

	def detect_expression(self, frame):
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
				return expression, confidence
			except Exception:
				pass

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		faces = self.face_detector.detectMultiScale(gray, 1.2, 5)
		if len(faces) == 0:
			return "Neutral", 20
		for x, y, width, height in faces:
			face_region = gray[y + height // 3:y + height, x:x + width]
			smiles = self.smile_detector.detectMultiScale(face_region, 1.7, 20)
			if len(smiles) > 0:
				return "Happy", min(95, 65 + len(smiles) * 10)
		return "Neutral", 60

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
		mouth_y = 112 if expression == "Happy" else 106 if expression == "Sad" else 112
		self.canvas.create_arc(130, mouth_y + 30, 180, 180, start=180, extent=180, outline=accent, width=3)
		self.canvas.create_text(160, 225, text=expression.lower(), fill=accent, font=("Arial", 12, "bold"))


if __name__ == "__main__":
	window = tk.Tk()
	MeimeiReactionApp(window)
	window.mainloop()
