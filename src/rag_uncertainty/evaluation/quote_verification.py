import unicodedata
import re
import difflib
import copy

MIN_QUOTE_CHARS = 10
MIN_QUOTE_COVERAGE = 0.9



def norm_quote(text) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    for old, new in(("≥", ">="), ("≤", "<="), ("\\geq", ">="), ("\\leq", "<="), ("–", "-"), ("—", "-")):
        text = text.replace(old, new)
    text = re.sub(r"(?<=\d)\s*[.,]\s*(?=\d)", "§", text)
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", "~", text)
    return "".join(c for c in text if c.isalnum() or c in "<>=%§~")

def facts(text: str) -> list[str]:
    return re.findall(r"[<>]=?\d*(?:[§~]\d+)*%?|\d+(?:[§~]\d+)*%?", text)

def quote_matches(part: str, text:str) ->bool:
    if part in text:
        return True
    matcher = difflib.SequenceMatcher(None, part, text, autojunk=False)
    anchor = matcher.find_longest_match(0,len(part),0,len(text))
    if anchor.size < 8:
        return False
    margin = max(5, len(part) // 10)
    start = max(0, anchor.b - anchor.a - margin)
    window = text[start:anchor.b - anchor.a + len(part) + margin]
    blocks = difflib.SequenceMatcher(None, part, window, autojunk = False).get_matching_blocks()
    coverage = sum(b.size for b in blocks if b.size >= 4) / len(part)
    return coverage >= MIN_QUOTE_COVERAGE and all(f in window for f in facts(part))

def verify_quotes(elements:list[dict], chunks:list) -> list[dict]:
    texts = [norm_quote(c.get("text", "") if isinstance(c, dict) else c) for c in chunks]
    checked = copy.deepcopy(elements)
    for element in checked:
        if not element["found"]:
            continue
        parts = [norm_quote(p) for p in re.split(r"\.\.\.|\u2026", element.get("quote") or "")]
        parts = [p for p in parts if p]
        ok = (sum(map(len, parts)) >= MIN_QUOTE_CHARS
              and any(all(quote_matches(p,t) for p in parts) for t in texts))
        element["quote_verified"] = ok
        element["found"] = ok
    return checked