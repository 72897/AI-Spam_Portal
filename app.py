from flask import Flask, request, render_template, jsonify
from scam_detector import analyse
import speech_recognition as sr
import os
import tempfile

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024

def verify_faces(image1_path, image2_path):
    # Loaded here, so the scam checker also runs on computers without dlib
    import face_recognition

    img1 = face_recognition.load_image_file(image1_path)
    img2 = face_recognition.load_image_file(image2_path)

    encodings1 = face_recognition.face_encodings(img1)
    encodings2 = face_recognition.face_encodings(img2)

    if len(encodings1) > 0 and len(encodings2) > 0:
        result = face_recognition.compare_faces([encodings1[0]], encodings2[0])
        distance = face_recognition.face_distance([encodings1[0]], encodings2[0])[0]
        return f"{'Match' if result[0] else 'No Match'} (difference {distance:.2f}, below 0.60 counts as a match)"
    return "No Face Detected"

def recognize_speech(audio_file):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file) as source:
        audio_data = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio_data)
        return text, None
    except sr.UnknownValueError:
        return None, "No speech could be understood in this recording"
    except sr.RequestError:
        return None, "The speech service could not be reached. Paste the words instead"

@app.route('/')
def home():
    return render_template('index.html')

def save_upload(upload):
    # Every request gets its own temporary file, so users never see each other's uploads
    suffix = os.path.splitext(upload.filename)[1]
    handle, path = tempfile.mkstemp(suffix=suffix)
    os.close(handle)
    upload.save(path)
    return path

@app.route('/verify_face', methods=['POST'])
def verify_face():
    id_image = request.files.get('id_image')
    live_image = request.files.get('live_image')
    if not id_image or not live_image:
        return jsonify({'error': 'Please upload both images'}), 400

    paths = []
    try:
        paths.append(save_upload(id_image))
        paths.append(save_upload(live_image))
        result = verify_faces(*paths)
    except ImportError:
        return jsonify({'error': 'Face matching needs the face_recognition package on the server'}), 501
    except OSError:
        return jsonify({'error': 'Please upload valid image files'}), 400
    finally:
        for path in paths:
            os.remove(path)
    return jsonify({'verification_result': result})

@app.route('/detect_spam', methods=['POST'])
def detect_spam():
    text = request.form.get('text', '').strip()
    if text:
        return jsonify({'transcription': text[:10000], **analyse(text[:10000])})

    audio = request.files.get('audio')
    if not audio:
        return jsonify({'error': 'Upload a recording or paste a message'}), 400

    path = save_upload(audio)
    try:
        text, problem = recognize_speech(path)
    except ValueError:
        return jsonify({'error': 'Please upload a WAV, AIFF or FLAC file'}), 400
    finally:
        os.remove(path)
    if problem:
        return jsonify({'error': problem}), 422
    return jsonify({'transcription': text, **analyse(text)})

if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')
