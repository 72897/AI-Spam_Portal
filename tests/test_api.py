import pytest

import app as website
from limiter import Limiter


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(website, "limiter", Limiter())
    return website.app.test_client()


def test_one_message(client):
    answer = client.post("/api/v1/check", json={"text": "Share your OTP now"})
    assert answer.status_code == 200
    assert answer.json["score"] >= 45 and "steps" in answer.json
    assert answer.headers["Access-Control-Allow-Origin"] == "*"


def test_many_messages_keep_their_order(client):
    results = client.post("/api/v1/check", json={"messages": ["See you at five", "Share your OTP now"]}).json["results"]
    assert results[0]["score"] < 25 <= results[1]["score"]


@pytest.mark.parametrize("body", [None, [], {}, {"text": ""}, {"text": 5}, {"text": "a" * 10_001}, {"messages": []}, {"messages": ["a"] * 51}, {"messages": ["a", None]}])
def test_wrong_requests(client, body):
    answer = client.post("/api/v1/check", json=body)
    assert answer.status_code == 400 and "error" in answer.json


def test_too_many_requests(client, monkeypatch):
    monkeypatch.setattr(website, "limiter", Limiter(most=2))
    codes = [client.get("/api/v1/model").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.get("/").status_code == 200


def test_the_limit_ends():
    time = [0.0]
    limiter = Limiter(most=1, seconds=60, now=lambda: time[0])
    assert limiter.wait_for("a") == 0
    assert limiter.wait_for("a") == 60
    assert limiter.wait_for("b") == 0
    time[0] = 61
    assert limiter.wait_for("a") == 0


def test_the_page_shows_the_measured_numbers(client):
    page = client.get("/api").get_data(as_text=True)
    assert "1031 messages" in page
