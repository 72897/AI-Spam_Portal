import pytest

from scam_detector import analyse, main


@pytest.mark.parametrize("text", [
    "I am calling from your bank, your account will be blocked, please share the OTP immediately",
    "This is CBI. You are under digital arrest, do not disconnect this video call",
    "Congratulations, you have won the lottery. Pay the processing fee to claim it",
    "Sir please install AnyDesk and tell me the PIN",
    "Aapka khata band ho jayega, OTP batao jaldi",
])
def test_scams(text):
    assert analyse(text)["verdict"] == "Likely a scam"


@pytest.mark.parametrize("text", [
    "Hi, are we still meeting for lunch tomorrow?",
    "Your OTP is 482913. Never share this OTP with anyone.",
    "Your parcel will arrive on Friday between 10 and 12",
    "The bank is closed on Sunday",
    "",
])
def test_normal_messages(text):
    assert analyse(text)["verdict"] == "No clear warning signs"


def test_score_never_passes_100_and_signs_are_explained():
    result = analyse("Police case! Share your OTP and PIN immediately, install AnyDesk, buy gift cards, don't tell anyone")
    assert result["score"] == 100
    assert all(sign["why"] and sign["words"] for sign in result["signs"])


def test_hindi_script():
    assert analyse("आपका खाता बंद हो जाएगा, तुरंत ओटीपी बताइए")["verdict"] == "Likely a scam"
    assert analyse("आप डिजिटल अरेस्ट में हैं")["verdict"] == "Likely a scam"
    assert analyse("अपना ओटीपी किसी को न बताएं।")["score"] == 0
    assert analyse("कल दोपहर को खाने पर मिलते हैं")["score"] == 0


def test_a_sign_is_counted_once_in_mixed_messages():
    names = [sign["name"] for sign in analyse("Share your OTP now. ओटीपी बताइए")["signs"]]
    assert names.count("Asks for a secret code") == 1


@pytest.mark.parametrize("text,sign", [
    ("Scan this QR code to receive your cashback", "Pay to receive money"),
    ("For the refund please enter your UPI PIN", "Pay to receive money"),
    ("Your son had an accident, send money", "Relative in trouble"),
    ("Hi mum, I lost my phone, this is urgent", "Relative in trouble"),
])
def test_refund_and_family_tricks(text, sign):
    assert sign in [found["name"] for found in analyse(text)["signs"]]


@pytest.mark.parametrize("text", ["Scan the menu at the table", "Your refund was sent on Monday", "Your son is waiting at school"])
def test_everyday_words_are_not_signs(text):
    assert analyse(text)["score"] == 0


def test_every_verdict_has_next_steps():
    assert "1930" in " ".join(analyse("You are under digital arrest")["steps"])
    assert "official website" in " ".join(analyse("You won the lottery")["steps"])
    assert analyse("Hello")["steps"]


def test_command_line(capsys):
    assert main(["You", "won", "the", "lottery"]) == 1
    assert "Prize or easy money" in capsys.readouterr().out
    assert main(["Hello"]) == 0
