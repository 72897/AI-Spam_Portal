"""Finds links that hide where they lead, without opening any of them."""
import re

SHORT = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "cutt.ly", "is.gd", "rb.gy", "shorturl.at"}
# A name in a link must belong to the real website
OFFICIAL = {
    "sbi": ("sbi.co.in", "onlinesbi.sbi", "bank.sbi"),
    "hdfc": ("hdfcbank.com", "hdfc.com", "hdfcbank.bank.in"),
    "icici": ("icicibank.com", "icici.bank.in"),
    "paytm": ("paytm.com", "paytm.in"),
    "phonepe": ("phonepe.com",),
    "amazon": ("amazon.in", "amazon.com"),
    "flipkart": ("flipkart.com",),
    "netflix": ("netflix.com",),
    "indiapost": ("indiapost.gov.in",),
}
LINK = re.compile(r"(?:https?://|www\.)[^\s<>\"']+|\b(?:[a-z0-9-]+\.)+(?:com|in|net|org|xyz|top|info|site|online|live|ly|gl|gd|co|at)\b(?:/[^\s<>\"']*)?", re.I)


def host_of(link):
    rest = re.sub(r"^https?://", "", link, flags=re.I)
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    # Everything before an @ is only a user name: sbi.co.in@bad.xyz leads to bad.xyz
    return authority.rsplit("@", 1)[-1].split(":")[0].lower().strip(".,;)").removeprefix("www.")


def check_link(link):
    """Return the reason why a link looks dangerous, or None."""
    host = host_of(link)
    if re.search(r"^(https?://)?[^/?#]*@", link, re.I) and re.match(r"https?://", link, re.I):
        return f"It really leads to {host}."
    if re.fullmatch(r"[\d.]+", host):
        return "It uses a bare number instead of a name."
    if host in SHORT:
        return "It is shortened, so nobody can see where it leads."
    if host.startswith("xn--") or ".xn--" in host:
        return "It uses letters that only look like normal ones."
    for name, sites in OFFICIAL.items():
        mine = any(host == site or host.endswith(f".{site}") for site in sites)
        if name in re.split(r"[.-]", host) and not mine:
            return f"It uses the name {name}, but the real site is {sites[0]}."
    return None


def dangerous_links(text):
    """List (link, reason) for every link that looks dangerous."""
    found = [(link.rstrip(".,;)"), check_link(link)) for link in LINK.findall(text)]
    return [(link, reason) for link, reason in found if reason]


def contacts(text):
    """Phone numbers and UPI addresses, which the helpline asks for in a report."""
    phones = re.findall(r"(?<!\d)(?:\+?91[\s-]?|0)?([6-9]\d{4}[\s-]?\d{5})(?!\d)", text)
    # An email address goes on with a dot and more letters after the name, a UPI address does not
    upi = re.findall(r"\b([\w.-]{2,}@[a-z]{2,})\b(?!\.[a-z])", text, re.I)
    clean = [re.sub(r"[\s-]", "", phone) for phone in phones]
    return {"phones": list(dict.fromkeys(clean)), "upi": list(dict.fromkeys(item.lower() for item in upi))}
