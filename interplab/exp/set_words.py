"""The word over a handful of sets, each one number: all low, high in enough of them, some of each, or neither. A plan gives the bars and the four words."""


def over_sets(ends, words, low, high, needed, cant="can't be told"):
    """`ends`: {set: its number}. `words`: (every set at `low` or under, `needed` or more at `high` or over, at least one of each, anything else). Returns (the word, the odd set
    the second word names, or None). With fewer than `needed` sets, or a number missing, `cant`."""
    all_low, mostly_high, split, between = words
    if len(ends) < needed or None in ends.values():
        return cant, None
    over = [s for s, x in ends.items() if x >= high - 1e-9]
    under = [s for s, x in ends.items() if x <= low + 1e-9]
    if len(under) == len(ends):
        return all_low, None
    if len(over) >= needed:
        odd = [s for s in ends if s not in over]
        return mostly_high, odd[0] if odd else None
    return (split, None) if over and under else (between, None)
