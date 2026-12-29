# AI-Spam_Portal

Flask app that transcribes call audio and checks whether two face photos match.
Deepfake detection is shown on the page but not implemented yet.

## Run it

```bash
python -m venv venv
venv\Scripts\activate        # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. Audio must be WAV, AIFF or FLAC. `face_recognition`
needs `dlib`, which requires CMake and a C++ compiler to install.
