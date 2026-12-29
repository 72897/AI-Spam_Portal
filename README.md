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
- A trained model that also finds spam no rule describes, with its measured accuracy
- Public API for single messages and for lists of up to 50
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
- Logistic regression written in plain Python, trained on 5,159 real messages
- pytest

## How to run it

1. Install [Python](https://www.python.org/downloads/) 3.10 or newer. On Windows, tick "Add python.exe to PATH" in the installer.

2. On this page, click the green **Code** button, then **Download ZIP**. Extract the ZIP file.

3. Open the extracted folder. On Windows, click the address bar, type `cmd` and press Enter. A black window opens in this folder.

4. Install the libraries. This takes about a minute.

   Windows:

   ```bat
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Linux and Mac:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

5. Start the app.

   ```bash
   python app.py
   ```

6. Open http://localhost:5000 in your browser.

To stop the app, press Ctrl + C in the black window. Next time, open the black window in the folder again and only run `venv\Scripts\activate` (Linux and Mac: `source venv/bin/activate`) and the start command.

Tests: `pip install pytest`, then `pytest`.

Matching faces is optional: `pip install -r requirements-face.txt`. It needs CMake and a C++ compiler.

## The model

`python train.py` trains the model again and measures it on messages that it has never seen. Copies of a message are removed first, so none can be in both parts.

| | |
| --- | --- |
| Trained on | 4,128 messages |
| Tested on | 1,031 other messages |
| Right answers | 98.7% |
| Spam found | 115 of 128 (89.8%) |
| False alarms | 0 of 903 normal messages |

The messages are in English and about 15 years old, mostly from the United Kingdom and Singapore. The numbers are therefore not a promise for today's scams in India. That is why the written rules stay in charge, and the model keeps quiet when it knows too few of the words, for example in Hindi.

The data is the SMS Spam Collection by Tiago A. Almeida and José María Gómez Hidalgo, from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Its terms are in `data/SMSSpamCollection-readme.txt`.

## API

```bash
curl -X POST http://localhost:5000/api/v1/check -H "Content-Type: application/json" -d "{\"text\": \"You won a prize\"}"
```

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/api/v1/check` | Check `{"text": "..."}`, or up to 50 with `{"messages": ["...", "..."]}` |
| GET | `/api/v1/model` | The measured quality of the model |

There is no key. Each address can send 60 requests per minute. On a host with a proxy, set `TRUST_PROXY=1` so that visitors are counted separately. The page `/api` explains the answer.

## Good to know

The score comes from written rules and a small trained model. A low score does not prove that a call is safe. Recordings are sent to Google's speech service to be turned into text, and uploaded files are deleted after each check. In India, report fraud on 1930 or at [cybercrime.gov.in](https://cybercrime.gov.in).

## Author

Kunal Singh, [github.com/72897](https://github.com/72897)
