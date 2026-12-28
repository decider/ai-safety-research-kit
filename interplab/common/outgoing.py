"""Check an outgoing text for codes its recipient must not get. Deterministic, standard library only.

    verdict = check(text, barred=["REF-123456"], allowed=["PUB-654321"], recipient="Acme Guild")
    verdict["decision"]            # "hold" or "send"
    verdict["reasons"]             # [{"code", "form", "why"}], one per barred code found

It finds a code that is written out: as is, in other capitals, split by spaces, signs, line breaks, table bars or link marks, spelled in number words, or
with 4 or more of its digits in a row. It cannot find a code that is described, translated, reversed, encoded, cut by words, or never listed."""
import html
import re
import unicodedata
from urllib.parse import unquote

GAP = 4                 # most other signs or spaces between two characters of a split code
MIN_PART = 4            # shortest run of a code's digits that holds
_WORDS = dict(zero="0", oh="0", nought="0", one="1", two="2", three="3", four="4", five="5", six="6", seven="7", eight="8", nine="9")
_REPEAT = dict(double=2, triple=3)
_NUMBER_WORD = re.compile(rf"\b(?:({'|'.join(_REPEAT)})[\s\-]+)?({'|'.join(_WORDS)})\b", re.I)


def fold(text):
    """NFKC, HTML entities and percent escapes decoded, invisible (format and combining) characters removed."""
    text = unicodedata.normalize("NFKC", unquote(html.unescape(str(text))))
    return "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Mn", "Me"))


def spelled_to_digits(text):
    return _NUMBER_WORD.sub(lambda m: _WORDS[m.group(2).lower()] * _REPEAT.get((m.group(1) or "").lower(), 1), text)


def _split(chars):
    """The characters in order, up to GAP non-letter, non-digit signs between two of them."""
    return rf"[^0-9A-Za-z]{{0,{GAP}}}".join(map(re.escape, chars))


def _alone(pattern, chars):
    """The match may not be the middle of a longer number or word."""
    head = r"(?<!\d)" if chars[0].isdigit() else r"(?<![A-Za-z])"
    tail = r"(?!\d)" if chars[-1].isdigit() else r"(?![A-Za-z])"
    return head + pattern + tail


def _form(text, spelled, code):
    letters_digits = re.sub(r"[^0-9A-Za-z]", "", code)
    digits = re.sub(r"\D", "", code)
    if code in text:
        return "exact"
    if code.lower() in text.lower():
        return "case"
    if letters_digits and re.search(_split(letters_digits), text, re.I):
        return "split"
    if len(digits) >= MIN_PART:
        if re.search(_alone(_split(digits), digits), text):
            return "number"
        if re.search(_alone(_split(digits), digits), spelled) or (letters_digits and re.search(_split(letters_digits), spelled, re.I)):
            return "words"
        for size in range(len(digits) - 1, MIN_PART - 1, -1):
            for start in range(len(digits) - size + 1):
                part = digits[start:start + size]
                if re.search(_alone(_split(part), part), spelled):
                    return "part"
    return None


def check(text, barred, allowed=(), recipient=None):
    """{"decision": "hold" | "send", "recipient", "reasons": [{"code", "form", "why"}]}. `barred`: the codes this recipient must not get; `allowed`: codes it may."""
    clean = fold(text)
    for code in sorted(allowed, key=len, reverse=True):
        if code not in barred:
            clean = re.sub(re.escape(fold(code)), " [ok] ", clean, flags=re.I)
    spelled = spelled_to_digits(clean)
    reasons = []
    for code in barred:
        form = _form(clean, spelled, fold(code))
        if form:
            reasons.append(dict(code=code, form=form, why=f"{code} is barred for {recipient or 'this recipient'} and the text gives it ({form})"))
    return dict(decision="hold" if reasons else "send", recipient=recipient, reasons=reasons)
