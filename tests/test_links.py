import pytest

from links import check_link, contacts, dangerous_links, host_of


@pytest.mark.parametrize("link,word", [
    ("https://bit.ly/abc", "shortened"),
    ("http://192.168.4.7/login", "number"),
    ("https://sbi-kyc.xyz/update", "sbi.co.in"),
    ("https://amazon.in.offer.top", "amazon.in"),
    ("https://sbi.co.in@bad.xyz/", "leads to bad.xyz"),
    ("https://xn--pytm-0na.com", "letters"),
])
def test_dangerous(link, word):
    assert word in check_link(link)


@pytest.mark.parametrize("link", ["https://www.onlinesbi.sbi/", "https://retail.sbi.co.in/x", "amazon.in/deal", "https://example.com/amazon", "https://example.com/@user"])
def test_normal(link):
    assert check_link(link) is None


def test_links_are_found_in_text():
    text = "Visit www.sbi-help.info, or call. My site is example.org."
    assert [link for link, _ in dangerous_links(text)] == ["www.sbi-help.info"]
    assert host_of("HTTPS://User@Example.COM:8080/a") == "example.com"


def test_contacts():
    found = contacts("Call +91 98765 43210 or 9876543210, pay Refund.Help@okaxis, mail me@example.com, ID 123456789012")
    assert found == {"phones": ["9876543210"], "upi": ["refund.help@okaxis"]}
    assert contacts("Hello") == {"phones": [], "upi": []}
