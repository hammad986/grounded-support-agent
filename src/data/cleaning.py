"""Text normalisation.

Everything keeps the original string alongside the cleaned one. Support
messages carry meaning in exactly the places aggressive cleaning destroys:
"?" and "!" are the difference between a question and a complaint, order
numbers are identifiers, and a bare t.co link in a customer message usually
means they attached a photo of the problem.

So cleaning here only does things that cannot lose meaning: unescape HTML,
drop the reply-target mentions and URLs after recording that they were there,
and collapse whitespace.
"""

import html
import re

URL = re.compile(r"https?://\S+")
MENTION = re.compile(r"@\w+")
WHITESPACE = re.compile(r"\s+")

# Twitter is full of curly quotes and dashes pasted from phones and word
# processors. Left alone, "don’t" tokenises to "don" + "t" while "don't"
# tokenises to "don't" — the same word becomes two different features.
UNICODE_PUNCT = str.maketrans(
    {
        "‘": "'", "’": "'", "“": '"', "”": '"',
        "–": "-", "—": "-", "…": "...", " ": " ",
    }
)

# CJK, Cyrillic, Arabic, Thai, Devanagari, Hangul — scripts that mean the
# message is not English. Emoji ranges are deliberately left out.
NON_LATIN = re.compile(
    r"[Ѐ-ӿ֐-׿؀-ۿऀ-ॿ"
    r"฀-๿぀-ヿ㐀-䶿一-鿿가-힯]"
)


def normalise(text: str) -> dict:
    """Returns the cleaned string plus the features cleaning would otherwise hide."""
    raw = text or ""
    out = html.unescape(raw).translate(UNICODE_PUNCT)

    urls = URL.findall(out)
    mentions = MENTION.findall(out)

    out = URL.sub(" ", out)
    out = MENTION.sub(" ", out)
    out = WHITESPACE.sub(" ", out).strip()

    return {
        "text": out,
        "raw_text": raw,
        "had_url": bool(urls),
        "n_mentions": len(mentions),
        "is_non_latin": bool(NON_LATIN.search(out)),
    }


def same_speaker_runs(turns: list[dict]) -> list[dict]:
    """Collapse back-to-back turns by the same speaker into one.

    Tesco, like most support teams here, splits long answers across numbered
    tweets ("... 1/3", "... 2/3"). Those are one reply, not three, and left
    alone they inflate turn counts and make the agent look like it is
    monologuing. Customers double-tweeting get merged by the same rule.
    """
    merged: list[dict] = []
    for turn in turns:
        if merged and merged[-1]["speaker"] == turn["speaker"]:
            prev = merged[-1]
            prev["text"] = f"{prev['text']} {turn['text']}".strip()
            prev["raw_text"] = f"{prev['raw_text']} {turn['raw_text']}".strip()
            prev["had_url"] = prev["had_url"] or turn["had_url"]
        else:
            merged.append(dict(turn))
    return merged
