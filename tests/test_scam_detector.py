import pytest

from scam_detector import analyse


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
