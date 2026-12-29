from flask import Flask, request, render_template, jsonify
from scam_detector import analyse, trained_model
from limiter import Limiter
from werkzeug.middleware.proxy_fix import ProxyFix
import speech_recognition as sr
import os
import tempfile

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024

# Behind the proxy of a host, the address of the visitor is in a header
if os.environ.get('VERCEL') or os.environ.get('TRUST_PROXY'):
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)

limiter = Limiter()
MOST_TEXT = 10_000
MOST_MESSAGES = 50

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

@app.before_request
def limit_api():
    if request.path.startswith('/api/v1/') and request.method != 'OPTIONS':
        wait = limiter.wait_for(request.remote_addr)
        if wait:
            return jsonify({'error': f'Too many requests. Try again in {wait} seconds.'}), 429, {'Retry-After': str(wait)}

@app.after_request
def allow_other_sites(response):
    # The API has no login and no cookies, so any website may use it
    if request.path.startswith('/api/v1/'):
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response

@app.route('/api')
def api_page():
    return render_template('api.html', report=trained_model().report)

@app.route('/api/v1/model')
def api_model():
    return jsonify(trained_model().report)

def is_message(text):
    return isinstance(text, str) and 0 < len(text.strip()) and len(text) <= MOST_TEXT

@app.route('/api/v1/check', methods=['POST'])
def api_check():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({'error': 'Send JSON, for example {"text": "You won a prize"}'}), 400
    if 'messages' in body:
        messages = body['messages']
        if not isinstance(messages, list) or not 0 < len(messages) <= MOST_MESSAGES or not all(map(is_message, messages)):
            return jsonify({'error': f'"messages" must be a list of 1 to {MOST_MESSAGES} texts with 1 to {MOST_TEXT} characters'}), 400
        return jsonify({'results': [analyse(text) for text in messages]})
    if not is_message(body.get('text')):
        return jsonify({'error': f'"text" must have 1 to {MOST_TEXT} characters'}), 400
    return jsonify(analyse(body['text']))

if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')
