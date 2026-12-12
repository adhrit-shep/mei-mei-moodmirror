# Mei Mei Mood Mirror

Mei Mei Mood Mirror uses your webcam to estimate facial expressions and show a
matching cat reaction. It currently recognizes Happy, Sad, Surprised, Angry,
Fearful, Disgusted, Contempt, and Neutral.

## Setup

On Windows, from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe meimei.py
```

The HSEmotion model downloads its weights the first time a face is analyzed.
Press `Esc` to exit fullscreen mode.

## Reaction images

Add your own PNG, JPG, or JPEG images to `images/`, using the matching
expression name (for example, `happy.jpg` or `contempt.png`). If an image is
missing, the app draws a simple built-in cat reaction. Only add images you own
or have permission to reuse.

The repository includes a Mei Mei reaction image for Contempt.

## Detection notes

The app uses the 8-class HSEmotion model. If HSEmotion is unavailable, it falls
back to DeepFace; the fallback does not classify Contempt. Recognition is an
estimate and may vary with lighting, camera quality, and facial expression.

## Tests

```powershell
py -m pip install -r requirements-dev.txt
py -m pytest
```
