import re

TYPE_PATTERNS = [
    ("электросварная", re.compile(r"электросварн", re.IGNORECASE)),
    ("бесшовная", re.compile(r"бесшовн", re.IGNORECASE)),
    ("обсадная", re.compile(r"обсадн", re.IGNORECASE)),
    ("НКТ", re.compile(r"\bНКТ\b", re.IGNORECASE)),
    ("насосно-компрессорная", re.compile(r"насосно[\s\-]компрессорн", re.IGNORECASE)),
]
SIZE_RE = re.compile(r"(\d{2,4})\s*[хx×]\s*(\d{1,2}[.,]\d{1,2}|\d{1,2})")
STEEL_RE = re.compile(r"(К\d{2,3}|[0-9]{2}[ГХ][0-9А-Яа-я]+|Х\d{2,3})")
STANDARD_RE = re.compile(r"(ГОСТ\s*[\d.\-]+|ТУ\s*[\d.\-]+|ТТТ[\d.\-]+)", re.IGNORECASE)


def extract_type(text):
    for name, pat in TYPE_PATTERNS:
        if pat.search(text):
            return name
    return None


def extract_size(text):
    m = SIZE_RE.search(text)
    if not m:
        return None, None
    return int(m.group(1)), float(m.group(2).replace(",", "."))


def extract_features(text):
    text = str(text or "")
    d, t = extract_size(text)
    return {
        "type": extract_type(text),
        "diameter": d,
        "thickness": t,
        "steel": (STEEL_RE.search(text).group(1) if STEEL_RE.search(text) else None),
        "standard": (STANDARD_RE.search(text).group(1) if STANDARD_RE.search(text) else None),
    }