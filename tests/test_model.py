import pytest

import train
from model import Model, features
from scam_detector import analyse


def test_numbers_and_links_become_their_shape():
    found = features("Call 09061701461 or text 87121, win £1000 at www.prize.com")
    assert {"<phone>", "<short number>", "<money>", "<link>"} <= found
    assert not any(any(sign.isdigit() for sign in item) for item in found)


def test_no_message_is_in_both_parts():
    learn, check = train.split(train.load())
    key = lambda text: " ".join(text.lower().split())
    assert not {key(text) for text, _ in learn} & {key(text) for text, _ in check}
    assert len(learn) + len(check) == len(train.load())


def test_the_saved_model_is_as_good_as_the_readme_says():
    model = Model()
    _, check = train.split(train.load())
    report = train.measure(model.weights, model.bias, check)
    assert {key: model.report[key] for key in report} == report
    assert report["precision"] >= 0.97 and report["recall"] >= 0.85


def test_spam_and_normal_messages():
    model = Model()
    assert model.check("Congratulations, you have won a free prize! Call now to claim") > 0.9
    assert model.check("Hi, are we still meeting for lunch tomorrow?") < 0.1


@pytest.mark.parametrize("text", ["आपका खाता बंद हो जाएगा", "ok", "zxqv wvut kjhg qqqq"])
def test_the_model_keeps_quiet_when_it_does_not_know(text):
    assert Model().check(text) is None


def test_spam_without_a_rule_is_still_suspicious():
    result = analyse("Free entry to win FA Cup tickets! Txt WIN to 80086 now, 150p per msg")
    assert result["score"] >= 25 and result["model"] > 0.5
    assert "Looks like known spam" in [sign["name"] for sign in result["signs"]]


def test_training_learns_a_simple_rule():
    weights, bias = train.fit([("win cash", 1), ("see you", 0)] * 20)
    assert weights["win"] > 0 > weights["see"]
