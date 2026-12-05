# Scam call checker

Checks a call recording or a message for the signs of a scam and explains each one. It can also compare two face photos.

## The problem it solves

Scam callers pretend to be a bank, the police or a courier and create panic. People share a code or install a screen sharing app before they have time to think.

**What users run into**

- "Digital arrest" and KYC calls sound official
- A plain "spam" label does not say what is wrong
- Checkers often know only English phrases
- Real bank messages that say "never share your OTP" are marked as scams

## Features

- Paste a message or upload a recording (WAV, AIFF or FLAC)
- Score from 0 to 100 with each warning sign and the words that caused it
- Clear next steps for every result, with the helpline number
- Knows common signs in English, in Hindi and in Hindi written in Latin letters
- Does not count warnings such as "never share your OTP"
- Finds links that hide where they lead, without opening them
- Lists phone numbers and UPI addresses for a report
- Knows fake job offers, parcel tricks and threats of loan apps
- Knows the refund trick with QR codes and the "relative in trouble" call
- Compares a face on an ID with a photo
- Works without the website too: `python scam_detector.py "Share your OTP"`

## Built with

- Python and Flask
- SpeechRecognition for turning calls into text
- face_recognition for comparing photos
- pytest

## Run it locally

```bash
git clone https://github.com/72897/AI-Spam_Portal.git
cd AI-Spam_Portal
python -m venv venv
venv\Scripts\activate        # Linux and Mac: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. Tests: `pytest`

`face_recognition` needs `dlib`, which needs CMake and a C++ compiler to install. The scam checker also works without it.

## Good to know

The score comes from written rules, not from a trained model. A low score does not prove that a call is safe. Recordings are sent to Google's speech service to be turned into text, and uploaded files are deleted after each check. In India, report fraud on 1930 or at [cybercrime.gov.in](https://cybercrime.gov.in).

## Author

Kunal Singh, [github.com/72897](https://github.com/72897)
