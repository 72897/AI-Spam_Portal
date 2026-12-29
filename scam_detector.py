"""Scores the words of a call or message against signs that scam calls have in common."""
import json
import re
import sys
from functools import cache

from links import contacts, dangerous_links
from model import Model
# name, points, explanation, pattern. English and common Hindi in Latin letters.
SIGNALS = [
    ("Asks for a secret code", 45, "Banks and companies never ask for an OTP, PIN, CVV or password.",
     r"\b(share|tell|give|send|confirm|read|provide|batao|bataiye|bata do|bhejo)\b.{0,40}\b(otp|o t p|one[- ]time (password|code)|pin|cvv|password|verification code)\b|\b(otp|pin|cvv|password)\b.{0,30}\b(batao|bataiye|bata do|bhejo|share|tell me)\b"),
    ("Remote access app", 40, "Screen sharing apps let a caller control your phone.",
     r"\b(any ?desk|team ?viewer|quick ?support|screen shar(e|ing)|rust ?desk)\b"),
    ("Threat of arrest", 40, "Police and courts do not arrest people over the phone or on a video call.",
     r"\b(arrest warrant|arrested|police case|legal action|money laundering|court case|narcotics)\b"),
    ("Digital arrest", 60, "There is no such thing in law. Hang up and call the cyber crime helpline on 1930.",
     r"\bdigital(ly)? arrest(ed)?\b"),
    ("Unusual payment", 35, "Gift cards, crypto and safe accounts are how scammers move money.",
     r"\b(gift cards?|bitcoin|crypto(currency)?|usdt|wire transfer|safe account|registration fee|processing fee|advance fee|refundable deposit)\b"),
    ("Prize or easy money", 30, "You cannot win a draw you never entered.",
     r"\b(lottery|lucky draw|you('ve| have)? won|prize money|jackpot|double your money|guaranteed (returns?|profit)|work from home.{0,30}(earn|income)|inaam)\b"),
    ("Account will be blocked", 25, "Fear of losing an account is used to stop you from checking.",
     r"\b(account|card|sim|number|kyc|electricity|connection|khata)\b.{0,40}\b(block(ed)?|suspend(ed)?|deactivated?|expired?|disconnect(ed)?|band ho)\b"),
    ("Pretends to be an authority", 15, "Call back on the number printed on your card or the official website.",
     r"\b(calling|speaking|bol rah[ae]|on behalf|this is)\b.{0,40}\b(bank|cbi|rbi|reserve bank|income tax|microsoft|police|trai|customs|courier)\b"),
    ("Pressure to hurry", 15, "A real company lets you think and call back.",
     r"\b(immediately|urgent(ly)?|right now|within \d+ (minutes?|hours?)|last chance|final warning|jaldi|turant|act now)\b"),
    ("Pay to receive money", 40, "You never need a QR code or your UPI PIN to receive money.",
     r"\b(scan|qr code|upi pin|collect request)\b.{0,60}\b(receive|refund|cashback|credited?|get your money)\b|\b(receive|refund|cashback)\b.{0,60}\b(scan|qr code|upi pin|collect request)\b"),
    ("Relative in trouble", 30, "Hang up and call the person on the number you already have.",
     r"\b(your (son|daughter|brother|sister|husband|wife|father|mother)|this is my new number|lost my phone)\b.{0,80}\b(accident|hospital|arrested|police|money|urgent(ly)?|kidnapped)\b"),
    ("Fake job offer", 30, "Real employers do not ask for money and do not pay for likes or reviews.",
     r"\b(part[- ]time job|job offer|work from home|online job)\b.{0,100}\b(telegram|whatsapp|per day|daily (income|payment)|no (interview|experience)|deposit|registration)\b|\b(like|review|rate)\b.{0,30}\b(videos?|hotels?|products?)\b.{0,40}\b(earn|paid|payment)\b"),
    ("Parcel trick", 30, "Check the parcel only in the app or on the website of the courier.",
     r"\b(parcel|package|courier|shipment)\b.{0,80}\b(illegal|drugs|seized|customs (duty|fee|charge)|on hold|(update|confirm|incomplete) .{0,12}address|address is (wrong|incomplete))\b"),
    ("Threat to shame you", 35, "This is a crime. Keep the messages as proof and report them on cybercrime.gov.in.",
     r"\b(send|share|leak|post|upload|viral)\b.{0,40}\b(your )?(photos?|pictures?|videos?)\b.{0,60}\b(contacts|family|friends|relatives|everyone|internet|social media)\b.{0,60}\b(pay|loan|money|unless|otherwise)\b|\b(pay|loan|unless|otherwise)\b.{0,80}\b(your )?(photos?|pictures?|videos?)\b.{0,40}\b(contacts|family|friends|relatives|viral|everyone)\b"),
    ("Asks for secrecy", 25, "Being told not to tell anyone is a strong warning sign.",
     r"\b(do(n't| not) (tell|inform|disconnect|hang up)|keep (this|it) (a )?(secret|confidential)|kisi ko mat bata)\b"),
    ("Contains a link", 10, "Do not open links from people you do not know.",
     r"https?://|\b(bit\.ly|tinyurl)\b|\bclick (on )?(the|this) link\b"),
]
# Hindi in its own script. \b does not work next to vowel signs, so these patterns do without it.
HINDI = [
    ("Asks for a secret code", 45, "Banks and companies never ask for an OTP, PIN, CVV or password.",
     r"(ओटीपी|otp|पिन|पासवर्ड|सीवीवी).{0,30}(बता|भेज|दीजिए|शेयर)"),
    ("Digital arrest", 60, "There is no such thing in law. Hang up and call the cyber crime helpline on 1930.",
     r"डिजिटल अरेस्ट"),
    ("Account will be blocked", 25, "Fear of losing an account is used to stop you from checking.",
     r"(खाता|कार्ड|सिम|केवाईसी|बिजली).{0,40}(बंद|ब्लॉक|कट)"),
    ("Prize or easy money", 30, "You cannot win a draw you never entered.", r"लॉटरी|इनाम|जैकपॉट"),
    ("Pressure to hurry", 15, "A real company lets you think and call back.", r"तुरंत|जल्दी|अभी के अभी"),
]
# Advice such as "never share your OTP" must not count against the bank that sends it
WARNING = re.compile(r"\b(never|do not|don't|please don't)\s+(ever\s+)?(share|tell|give|send|disclose|reveal)\b[^.!?]*", re.I)
PATTERNS = [(name, points, why, re.compile(pattern, re.I)) for name, points, why, pattern in SIGNALS + HINDI]


STEPS = {
    "Likely a scam": [
        "End the call or do not answer the message.",
        "Do not pay, do not open links and do not share any code.",
        "If money is already gone, call the cyber crime helpline 1930 at once and report it on cybercrime.gov.in.",
    ],
    "Suspicious": [
        "Do not use the number or link from this message.",
        "Contact the company with the number on its official website or on your card.",
    ],
    "No clear warning signs": ["This check only knows common signs. If something feels wrong, ask somebody you trust."],
}


@cache
def trained_model():
    return Model()


def analyse(text):
    """Return a score from 0 to 100, a verdict, and the signs that were found."""
    cleaned = WARNING.sub(" ", text.replace("\u2019", "'"))
    # In Hindi the refusal comes last: "OTP kisi ko na bataye"
    cleaned = re.sub(r"[^।.!?]*(किसी को|कभी)[^।.!?]*(न|ना|मत|नहीं)\s[^।.!?]*", " ", cleaned)
    found = []
    for name, points, why, pattern in PATTERNS:
        match = pattern.search(cleaned)
        if match and all(sign["name"] != name for sign in found):
            found.append({"name": name, "points": points, "why": why, "words": match.group(0).strip()})
    for link, reason in dangerous_links(text)[:1]:
        found.append({"name": "Dangerous link", "points": 30, "why": reason, "words": link})
    # The rules explain a scam, the model also knows spam that no rule describes
    # It reads the text without advice such as "never share your OTP", like the rules do
    likely = trained_model().check(cleaned)
    if likely is not None and likely >= 0.5:
        words = ", ".join(word for word in trained_model().reasons(cleaned) if not word.startswith("<"))
        found.append({"name": "Looks like known spam", "points": 25, "why": f"The trained model is {likely:.0%} sure.", "words": words})
    score = min(100, sum(sign["points"] for sign in found))
    verdict = "Likely a scam" if score >= 50 else "Suspicious" if score >= 25 else "No clear warning signs"
    return {"score": score, "verdict": verdict, "signs": found, "steps": STEPS[verdict], "contacts": contacts(text),
            "model": None if likely is None else round(likely, 3)}


def main(words):
    as_json = "--json" in words
    text = " ".join(word for word in words if word != "--json") or sys.stdin.read()
    result = analyse(text)
    if as_json:
        print(json.dumps(result, ensure_ascii=True))
        return 1 if result["score"] >= 25 else 0
    print(f"{result['verdict']} ({result['score']} out of 100)")
    for sign in result["signs"]:
        print(f"- {sign['name']}: \"{sign['words']}\". {sign['why']}")
    return 1 if result["score"] >= 25 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
