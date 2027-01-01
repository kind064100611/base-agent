"""Machine query values; this module never reads an utterance."""

NEEDS_BASELINE = "needs_baseline"


def is_month(value: str) -> bool:
    return (len(value) == 7 and value[4] == "-" and value.isascii()
            and value[:4].isdigit() and value[5:].isdigit()
            and int(value[:4]) > 0 and 1 <= int(value[5:]) <= 12)


def is_comparison(value: str) -> bool:
    return value in ("none", "yoy", "mom", NEEDS_BASELINE) or is_month(value)


def baseline(value: str, current: str) -> str:
    year, number = map(int, current.split("-"))
    if value == "yoy":
        return f"{year - 1:04}-{number:02}"
    if value == "mom":
        return f"{year - (number == 1):04}-{number - 1 or 12:02}"
    return value
