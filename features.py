"""
features.py
-----------
This file turns a URL (text) into numbers that a Machine Learning model can understand.
It also contains explain_url(), which tells us WHY a URL looks suspicious.

Both train.py and app.py import this file, so the SAME rules are used
for training and for predicting.
"""

import re
from urllib.parse import urlparse

# Words that phishing websites often use to trick people
SUSPICIOUS_WORDS = ["login", "verify", "secure", "account", "update", "free", "paypal", "bank"]

# The names of our 10 features, in a fixed order.
# The model must always receive the features in this same order.
FEATURE_NAMES = [
    "url_length",        # 1. how many characters the URL has
    "has_ip",            # 2. 1 if URL has an IP address like 192.168.1.1
    "has_at",            # 3. 1 if URL has the @ symbol
    "num_dots",          # 4. how many dots
    "num_slashes",       # 5. how many slashes
    "has_https",         # 6. 1 if URL starts with https
    "has_suspicious",    # 7. 1 if URL has a suspicious word
    "has_hyphen",        # 8. 1 if the domain has a hyphen (-)
    "has_double_slash",  # 9. 1 if there is a // redirect after the protocol
    "subdomain_length",  # 10. length of the subdomain (e.g. 'mail' in mail.google.com)
]


def get_host(url):
    """Return the domain part of a URL, e.g. 'www.google.com'."""
    # urlparse needs a scheme (http://) to find the host correctly.
    # If the user typed only 'google.com', we add 'http://' just for parsing.
    if "://" not in url:
        url = "http://" + url
    try:
        host = urlparse(url).hostname      # hostname is lowercase and has no port
    except ValueError:
        # Real-world data has broken URLs (for example with a stray '[').
        # In that case we find the host by hand: text between '//' and the first '/', '?' or '#'.
        host = url.split("://", 1)[1]
        for separator in "/?#":
            host = host.split(separator)[0]
        host = host.split("@")[-1].lower()
    return host if host else ""


def find_suspicious_words(url):
    """Return a list of suspicious words found in the URL."""
    url_lower = url.lower()
    return [word for word in SUSPICIOUS_WORDS if word in url_lower]


def get_subdomain(host):
    """
    Return the subdomain of a host.
    Example: 'mail.google.com' -> 'mail'
    (Simple version: everything before the last two parts of the domain.
    A leading 'www' is ignored because every normal website has it.)
    """
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    if len(parts) <= 2:
        return ""                      # no subdomain
    return ".".join(parts[:-2])


def has_ip_address(url):
    """True if the URL contains something like 192.168.1.1"""
    return re.search(r"(\d{1,3}\.){3}\d{1,3}", url) is not None


def extract_features(url):
    """
    MAIN FUNCTION: takes a URL string and returns a dictionary of the 10 features.

    NOTE: Many URLs in the real dataset are written WITHOUT 'http://' or 'https://'
    (for example 'www.example.com/login'). So we measure length and slashes on the
    URL with the protocol removed. That way 'https://google.com' and 'google.com'
    look the same to the model, except for the has_https feature.
    """
    url = str(url).strip()
    host = get_host(url)

    # Remove 'http://' or 'https://' (if present) and keep the rest
    rest = url.split("://", 1)[1] if "://" in url else url

    # A browser treats 'google.com' and 'google.com/' as the same page, so we do too.
    # (In the dataset, almost every legit URL ends with '/', so this keeps things fair.)
    if "/" not in rest and "?" not in rest and "#" not in rest:
        rest = rest + "/"

    features = {
        "url_length": len(rest),
        "has_ip": int(has_ip_address(url)),
        "has_at": int("@" in url),
        "num_dots": url.count("."),
        "num_slashes": rest.count("/"),
        "has_https": int(url.lower().startswith("https")),
        "has_suspicious": int(len(find_suspicious_words(url)) > 0),
        "has_hyphen": int("-" in host),
        "has_double_slash": int("//" in rest),
        "subdomain_length": len(get_subdomain(host)),
    }
    return features


def explain_url(url):
    """
    EXPLAINABILITY: returns a list of reasons (simple English)
    saying which warning signs were found in the URL.
    If nothing suspicious is found, the list has one 'no warning signs' message.
    """
    url = str(url).strip()
    f = extract_features(url)
    reasons = []
    typed_plain_http = url.lower().startswith("http://")   # user clearly typed http://

    if f["has_ip"]:
        reasons.append("Contains an IP address instead of a website name")
    if f["has_at"]:
        reasons.append("Has an @ symbol (browsers ignore everything before it, so it can hide the real site)")

    words = find_suspicious_words(url)
    if words:
        quoted = ", ".join("'" + w + "'" for w in words)
        reasons.append("Contains suspicious word(s): " + quoted)

    if f["url_length"] > 75:
        reasons.append("Too long URL (" + str(f["url_length"]) + " characters)")
    if f["num_dots"] > 4:
        reasons.append("Too many dots (" + str(f["num_dots"]) + ")")
    if f["num_slashes"] > 5:
        reasons.append("Too many slashes (" + str(f["num_slashes"]) + ")")
    if typed_plain_http:
        reasons.append("Uses http:// and not HTTPS (not a secure connection)")
    if f["has_hyphen"]:
        reasons.append("Has a hyphen (-) in the domain name")
    if f["has_double_slash"]:
        reasons.append("Has a double slash '//' that may redirect to another site")
    if f["subdomain_length"] > 15:
        reasons.append("Very long subdomain (" + str(f["subdomain_length"]) + " characters)")

    if not reasons:
        reasons.append("No warning signs found in this URL")
    return reasons


# Quick test: run  python features.py
if __name__ == "__main__":
    test_url = "http://192.168.1.1/verify@paypal-login.com/account"
    print("URL:", test_url)
    print("Features:", extract_features(test_url))
    print("Reasons:")
    for r in explain_url(test_url):
        print(" -", r)
