"""Recurring wrong words in the gemma27b captions (docs/FINDINGS.md Finding 4): how to find them and how to fix them.

A rule fires when the English has a word, the Urdu has a wrong word for it, and (for some rules) the right Urdu
word is absent. Its fixer replaces the wrong word, adjusts the words that must agree with it, and drops leftovers
of the same mistake (زیرہ گہرے -> زرافے). Rules are matched on text without vowel marks; nothing else is rewritten.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

MARKS = re.compile("[\u064B-\u0652\u0654-\u065F\u0670]")
EDGE = re.compile(r"^([(\"'“”]*)(.*?)([)\"'“”.,،۔؛:!?؟]*)$", re.S)
WOLF = {"بھیڑیا", "بھیڑیے", "بھیڑیوں", "بھیڑئے", "بھیڑئیے"}
POST = set("میں کا کی کے کو سے پر نے تک".split())
OBL = POST | set("والا والے والی جیسا جیسے جیسی نما".split())
OBLIQUE = {"چھوٹا": "چھوٹے", "بڑا": "بڑے", "لمبا": "لمبے", "پرانا": "پرانے", "اونچا": "اونچے", "اکیلا": "اکیلے", "دوسرا": "دوسرے",
           "کا": "کے", "اپنا": "اپنے", "کھڑا": "کھڑے", "ہوا": "ہوئے", "پیلا": "پیلے", "نیلا": "نیلے", "کالا": "کالے"}
NUM = set("دو تین چار پانچ چھ سات آٹھ کئی کچھ چند بہت مختلف متعدد دونوں درجنوں".split())
FEM = {"کا": "کی", "کے": "کی", "اپنا": "اپنی", "اپنے": "اپنی", "بڑا": "بڑی", "بڑے": "بڑی", "لمبا": "لمبی", "لمبے": "لمبی",
       "چھوٹا": "چھوٹی", "چھوٹے": "چھوٹی", "پرانا": "پرانی", "پرانے": "پرانی", "ہوا": "ہوئی", "ہوئے": "ہوئی", "والا": "والی",
       "والے": "والی", "پھیلے": "پھیلی", "کٹے": "کٹی", "پورے": "پوری", "پکے": "پکی"}
MASC = {"کی": "کا", "اپنی": "اپنا", "بڑی": "بڑا", "لمبی": "لمبا", "چھوٹی": "چھوٹا", "پرانی": "پرانا", "ہوئی": "ہوا", "والی": "والا",
        "گندی": "گندا", "دوہری": "دوہرا", "گہری": "گہرا", "نیلی": "نیلا", "سجی": "سجا", "رکھی": "رکھا", "کھلی": "کھلا", "پیلی": "پیلا"}


def strip_marks(s: str) -> str:
    return MARKS.sub("", s)


class Tokens:
    """A caption as tokens; `k` is each token's bare form (no vowel marks, no punctuation)."""

    def __init__(self, text: str):
        self.t = text.split(" ")
        self._keys()

    def _keys(self):
        self.k = [strip_marks(EDGE.match(x).group(2)) for x in self.t]

    def key(self, i):
        return self.k[i] if 0 <= i < len(self.k) else ""

    def ends(self, i):  # punctuation after token i closes the phrase
        return bool(EDGE.match(self.t[i]).group(3))

    def put(self, i, n, new):
        """Replace n tokens from i with `new`, keeping the opening and closing punctuation."""
        a = EDGE.match(self.t[i]).group(1) if n == 1 else EDGE.match(self.t[i]).group(1).replace("(", "")
        b = EDGE.match(self.t[i + n - 1]).group(3)
        if "(" not in a:
            b = b.replace(")", "")
        self.t[i:i + n] = [a + new + b] if new else ([b] if b else [])
        self.t = " ".join(self.t).split(" ")
        self._keys()

    def oblique(self, i):  # does the phrase ending at token i stand before a postposition?
        return not self.ends(i) and self.key(i + 1) in OBL

    def plural(self, i):
        """A number word before the noun, in the same phrase (not across a postposition, ایک or a comma)."""
        for j in range(i - 1, max(-1, i - 4), -1):
            if self.k[j] in NUM or self.k[j] in ("جوڑا", "جوڑے"):
                return True
            if self.k[j] in POST or self.k[j] in ("ایک", "اور") or self.ends(j):
                return False
        return False

    def single(self, i):
        """ایک or a singular adjective in the same phrase as the noun."""
        for j in range(i - 1, max(-1, i - 4), -1):
            if self.k[j] in ("ایک", "تنہا", "اکیلا", "اکیلے", "لمبا", "چھوٹا", "بڑا", "بالغ", "یہ", "دوسرا"):
                return True
            if self.k[j] in POST or self.k[j] == "اور" or self.ends(j):
                return False
        return False

    def agree(self, i, table, oblique=False):
        """Make the run of adjectives / possessives just before token i agree in gender."""
        j = i - 1
        while j >= 0 and self.k[j] in table and not self.ends(j):
            new = table[self.k[j]]
            if oblique and new.endswith("ا"):
                new = new[:-1] + ("ئے" if new == "ہوا" else "ے")
                new = "ہوئے" if new.startswith("ہو") else new
            self.t[j] = new
            j -= 1
        self._keys()


FEM_VERB = {"رہا": "رہی", "رہے": "رہی", "کھڑا": "کھڑی", "کھڑے": "کھڑی", "بیٹھا": "بیٹھی", "بیٹھے": "بیٹھی", "لیٹا": "لیٹی", "ہوا": "ہوئی",
            "ہوئے": "ہوئی", "رکھا": "رکھی", "رکھے": "رکھی", "سجا": "سجی", "سجے": "سجی", "پڑا": "پڑی", "پڑے": "پڑی", "دیا": "دی", "گیا": "گئی",
            "گئے": "گئی", "بندھا": "بندھی", "کرتا": "کرتی", "لگے": "لگی", "کٹے": "کٹی", "دیتا": "دیتی"}


def fem_verbs(x: Tokens, i: int):
    """The noun at i became feminine: make the verb of its clause agree, when the noun is the clause's subject."""
    if x.key(i + 1) in OBL | {"اور"} or x.ends(i):
        return
    for j in range(i + 1, len(x.t)):
        if x.key(j) in FEM_VERB and not (x.key(j) == "سجا" and x.key(j + 1).startswith("رہ")):
            x.t[j] = x.t[j].replace(x.key(j), FEM_VERB[x.key(j)])
        if x.key(j) in ("ہے", "ہیں", "جبکہ", "جو", "جس") or x.ends(j):
            break
    x._keys()


def masc_verbs(x: Tokens, i: int, many: bool):
    """تکیے رکھی ہوئی ہیں -> تکیے رکھے ہوئے ہیں, only when the participle directly follows the noun."""
    end = "ے" if many else "ا"
    if x.key(i + 1) in ("رکھی", "بکھری", "پڑی", "لگی", "سجی") and not x.ends(i):
        x.t[i + 1] = x.key(i + 1)[:-1] + end + x.t[i + 1][len(x.key(i + 1)):]
        if x.key(i + 2) == "ہوئی":
            x.t[i + 2] = "ہوئے" if many else "ہوا"
        elif x.key(i + 2) == "گئی":
            x.t[i + 2] = "گئے" if many else "گیا"
        x._keys()


def paren_after(x: Tokens, j: int) -> int:
    """Tokens in a '(gloss)' right after token j, e.g. دھلوان (sink)."""
    if x.ends(j) or j + 1 >= len(x.t) or not x.t[j + 1].startswith("("):
        return 0
    for n in range(1, 5):
        if j + n < len(x.t) and ")" in x.t[j + n]:
            return n
    return 0


def span(x: Tokens, i: int, junk: Callable[[str], bool]) -> int:
    """Length of the wrong word at i plus the leftovers and the gloss that follow it."""
    n = 1
    while i + n < len(x.t) and not x.ends(i + n - 1) and x.key(i + n) and junk(x.key(i + n)) and not x.t[i + n].startswith("("):
        n += 1
    return n + paren_after(x, i + n - 1)


def each(words: str, fn):
    """Fixer that calls fn(x, i, en) at every token whose bare form is one of `words`."""
    ws = set(words.split("|"))

    def fix(text, en):
        x = Tokens(text)
        i = 0
        while i < len(x.t):
            if x.key(i) in ws:
                fn(x, i, en)
            i += 1
        return " ".join(x.t)
    return fix


def swap(x: Tokens, i: int, n: int, new: str, oblique: bool):
    x.put(i, n, new)
    if oblique:
        x.agree(i, OBLIQUE)


def noun(words, sg, sg_obl=None, pl=None, pl_obl=None, plural_forms="", junk="", src_plural=None, was=None, now=None):
    """Swap a noun, choosing the form from number and the following postposition.
    was/now: old and new gender ('m'/'f'), given only when they differ, so preceding words are re-agreed."""
    sg_obl, pl = sg_obl or sg, pl or sg_obl or sg
    pl_obl = pl_obl or pl
    pf, jk = set(plural_forms.split("|")), set(junk.split("|")) - {""}

    def fn(x, i, en):
        n = span(x, i, lambda w: w in jk)
        many = x.key(i) in pf or x.plural(i) or bool(src_plural and re.search(src_plural, en) and not x.single(i))
        obl = x.oblique(i + n - 1)
        x.put(i, n, (pl_obl if obl else pl) if many else (sg_obl if obl else sg))
        if was and was != now:
            x.agree(i, FEM if now == "f" else MASC, oblique=(obl or many) and now == "m")
            if now == "f":
                fem_verbs(x, i)
            else:
                masc_verbs(x, i, many)
    return each(words, fn)


def mapping(pairs: dict, junk="", was=None, now=None):
    """Swap form for form, when the wrong and the right word inflect alike."""
    jk = set(junk.split("|")) - {""}

    def fn(x, i, en):
        n = span(x, i, lambda w: w in jk)
        obl = x.oblique(i + n - 1)
        x.put(i, n, pairs[x.key(i)])
        if was and was != now:
            x.agree(i, FEM if now == "f" else MASC, oblique=obl)
            if now == "f":
                fem_verbs(x, i)
    return each("|".join(pairs), fn)


# --- fixers that need more than a noun swap ---------------------------------------------------------------------
GIRAFFE_JUNK = set("گہرے گہری گہرا گہرہ گہریں گاہیں گاہ گاہوں گوں گربت گرب گربہ گربے گروں پشت پشتیں پشتوں دار گانے گھڑ پھڑکی بردار "
                   "بر بروں نفہ گھیر گھیرے گھیروں گیرہ گشتوں گھٹ گھوڑے گھوڑا گھوڑوں پھٹنے فراتوں گھریبی جانور جانوروں گردنیں گردنوں".split())


def _giraffe(x, i, en):
    n = span(x, i, lambda w: w in GIRAFFE_JUNK and not (w.startswith("گہر") and re.search("deep|dark", en)))
    if x.key(i + n - 1) in ("پشت", "گردن") and x.oblique(i + n - 1):
        n -= 1
    tail = x.k[i:i + n]
    if x.key(i + n) in ("کے", "کی") and not x.ends(i + n - 1):  # زیرہ کی گردن والے جانور, زیرہ کے جانوروں
        for m in (2, 4):
            if (x.key(i + n + m - 1) in ("جانور", "جانوروں") and x.key(i).startswith("زیر") and x.key(i + n + m + 1) != "باغ"
                    and (m == 2 or x.key(i + n + 2) in ("والے", "والا"))):
                tail = tail + [x.key(i + n + m - 1)]
                n += m
                break
    many = (x.key(i).endswith("وں") or x.key(i) == "زیبراؤں" or x.plural(i) or any(w in ("جانوروں", "گاہیں", "گوں", "بروں", "گروں", "پشتیں") for w in tail)
            or (bool(re.search(r"giraffes|\b(two|three|several|group|herd|couple)\b", en)) and not x.single(i)))
    obl = x.oblique(i + n - 1)
    swap(x, i, n, ("زرافوں" if obl else "زرافے") if many else ("زرافے" if obl else "زرافہ"), obl)


TOY = re.compile(r"^(والا|والے|والی|ہوئے|ہوئی|نما|ریچھ|ریچھوں|بھال.*|کھلون.*|جانور|جانوروں|گڑیا|گڑی.*|گڑھ.*|گڈھ.*|گولی|ریڑھی.*|ریئر|بیئر|بیئرز|گودے|کھڑگوشے|ٹیڈی|بھیڑی.*|بھیڑئ.*)$")


def _teddy(x, i, en):
    toy = bool(re.search(r"teddy|stuffed|toy", en))
    if not toy:  # a real bear
        n = span(x, i, lambda w: w in ("ریچھ", "ریچھوں"))
        many = x.key(i).endswith("وں") or x.plural(i)
        x.put(i, n, "ریچھوں" if many and x.oblique(i + n - 1) else "ریچھ")
        return
    n = span(x, i, lambda w: bool(TOY.match(w)))
    words = x.k[i:i + n]
    if re.search(r"^(ریچھ|ریچھوں|بھالو|بھالوؤں|ٹیڈی بیئر|بیئر)$", x.key(i - 2)) and x.key(i - 1) == "کے":  # ریچھ کے گڑھے
        i, n = i - 2, n + 2
    many = any(w.endswith("وں") for w in words) or x.plural(i) or (bool(re.search("bears", en)) and not x.single(i))
    x.put(i, n, "ٹیڈی بیئرز" if many and x.oblique(i + n - 1) else "ٹیڈی بیئر")


def teddy(words):
    """_teddy at each wrong word, then drop what is left of the same phrase (ٹیڈی بیئر کے خرسہ, ٹیڈی ٹیڈی بیئر)."""
    base = each(words, _teddy)
    letters = r"[\u0620-\u065F\u066E-\u06D3]*"

    def fix(text, en):
        t = base(text, en)
        t = re.sub(rf"ٹیڈی بیئر (?:کے )?(?:خرس|بھرس|کھرس){letters}", "ٹیڈی بیئر", t)
        t = re.sub(r"(?:ٹیڈی (?:بیئر )?)+(ٹیڈی بیئر)", r"\1", t)
        # ٹیڈی بیئر کے کھلونے کے -> ٹیڈی بیئر کے
        return re.sub(r"(ٹیڈی بیئرز?) (?:کے|کی) (?:کھلونے|کھلونوں|کھلونا|گڑیا|جانور|ٹیڈی بیئرز?)(?= |۔|،)", r"\1", t)
    return fix


def _pit(x, i, en):
    if re.search(r"teddy|bear", en):
        return _teddy(x, i, en)
    w = x.key(i)
    if x.key(i + 1) in ("ہوئے", "ہوئی", "ہوا") and not x.ends(i):  # گڑھے ہوئے جانور = stuffed animals
        return x.put(i, 1, "بھرے")
    if re.search(r"\bdoll", en):
        many = w.endswith("وں") or x.plural(i) or (bool(re.search(r"\bdolls\b", en)) and x.key(i - 1) != "ایک")
        obl = x.oblique(i) or (x.key(i + 1) == "اور" and x.key(i + 3) in POST)
        x.put(i, 1, ("گڑیوں" if obl else "گڑیاں") if many else "گڑیا")
        x.agree(i, FEM)
        return
    n = span(x, i, lambda q: q in ("والے", "والا", "کھلونے", "کھلونوں", "کھلونا", "جانور", "جانوروں"))
    many = w.endswith("وں") or x.plural(i) or (bool(re.search(r"animals|toys", en)) and x.key(i - 1) != "ایک")
    obl = x.oblique(i + n - 1)
    if x.key(i - 1) == "اور" and x.key(i - 2).startswith("کھلون"):  # toys and stuffed animals
        return x.put(i, n, "بھرے ہوئے جانوروں" if obl else "بھرے ہوئے جانور")
    x.put(i, n, ("کھلونوں" if obl else "کھلونے") if many else ("کھلونے" if obl else "کھلونا"))


def _living_room(x, i, en):
    if x.key(i - 1) in ("کمرہ", "کمرے", "کمرا", "کمرۂ"):
        x.put(i - 1, 2, "رہنے کے کمرے" if x.oblique(i) else "رہنے کا کمرہ")


def _hydrant(text, en):
    return re.sub(r"آتش\s?فشاں(\s(?:نل|نلکا|نلکے|نلکہ|نلی|آبگیر|پمپ|کنال|کنڈا|پائپ|پول|ٹاور|ہائیڈرنٹ)(?![\u0620-\u065F\u066E-\u06D3]))?", "فائر ہائیڈرنٹ", text)


def _scissors(x, i, en):
    if x.key(i + 1) in ("چیزیں", "کپڑے", "دھات") and not x.ends(i):
        return
    n = span(x, i, lambda w: w in ("کاٹھی", "کٹرنی"))
    x.put(i, n, {"وں": "قینچیوں", "اں": "قینچیاں"}.get(x.key(i)[-2:], "قینچی"))
    if x.key(i - 1) not in ("ہوئے", "ہوا"):  # پکڑے ہوئے قینچی: that word belongs to the person
        x.agree(i, FEM)


def _apron(x, i, en):
    x.put(i, 1, "ایپرن")
    x.agree(i, MASC)
    if x.key(i + 1) in ("بندھ", "بندھے", "بندھی", "باندھی"):
        past = "نے" in x.k[max(0, i - 4):i] and x.key(i + 2) == "ہوئی"  # جس نے ایپرن باندھا ہوا ہے
        x.t[i + 1] = "باندھ" if x.key(i + 1) == "بندھ" else "باندھا" if past else "باندھے"
        if x.key(i + 2) == "ہوئی":
            x.t[i + 2] = "ہوا" if past else "ہوئے"
        x._keys()


def _paddle(x, i, en):
    if x.key(i + 2) == "ٹوپی":  # a straw hat, not the paddle
        return x.put(i, 1, "تنکوں")
    nxt, prv = x.key(i + 1), x.key(i - 1)
    if "pizza" in en:
        x.put(i, 1, "تختے" if x.oblique(i) else "تختہ")
        return x.agree(i, MASC, oblique=x.oblique(i))
    if x.key(i).startswith("چٹائ") and nxt == "پر":  # چٹائی پر کھڑا: the board or raft being stood on
        return x.put(i, 1, "بیڑے" if "raft" in en else "سرف بورڈ" if re.search("surf", en) else "بورڈ")
    n = span(x, i, lambda w: False)
    x.put(i, n, "چپوؤں" if x.key(i).endswith("وں") and x.oblique(i + n - 1) else "چپو")
    x.agree(i, MASC, oblique=x.oblique(i))
    v = x.key(i + 1)  # paddling: چٹکی لے رہا ہے, چٹائی کرتے ہوئے, چٹائی کھینچ کر
    verb = {"لے": "چلا", "کھینچ": "چلا", "کر": "چلا", "لگا": "چلا", "کرتے": "چلاتے", "لیتے": "چلاتے", "کرنے": "چلانے", "لگانے": "چلانے", "کھینچتے": "چلاتے"}
    if v in verb and re.search(r"paddl(es|ing|e )|row", en) and x.key(i + 2) != "ہوئے" or v in ("کرتے", "لیتے", "کرنے", "لگانے", "کھینچ", "کر"):
        x.t[i + 1] = verb.get(v, v)
        x._keys()


def _trunk(x, i, en):
    n = span(x, i, lambda w: w in ("منہ", "سر", "حصے", "سورا", "سونڈ", "سوند", "سوڈ", "ہوئے", "کنارے"))
    if x.key(i + n) in ("دانت", "درخت", "دروازے") or "ہو کر" in " ".join(x.k[i + 1:i + 3]):
        return
    x.put(i, n, "سونڈوں" if x.key(i).endswith("وں") else "سونڈ")
    x.agree(i, FEM)


def _wolf(x, i, en):
    nxt = x.key(i + 1)
    if re.search(r"sheep ?-?dog", en) and (nxt in ("کتا", "کتے") or any(w.startswith("بھیڑ") and w not in WOLF for w in x.k)):
        n = 2 if nxt in ("کتا", "کتے") else 1
        x.put(i, n, "گلہ بان کتے" if x.oblique(i + n - 1) else "گلہ بان کتا")
    elif nxt in ("بلی", "کالی", "پالتو", "سفید", "کتا", "کتے", "بلیاں") and re.search(r"furry|fluffy|shaggy|fuzzy|wool", en):
        x.put(i, 1, "گھنے بالوں والی" if re.search(r"\bcat|kitten", en) else "گھنے بالوں والے" if nxt == "کتے" else "گھنے بالوں والا")
    elif re.search(r"sheep|lamb", en):
        n = span(x, i, lambda w: w in ("بکری", "بکریاں", "بھیڑ", "والا"))
        many = x.key(i).endswith("وں") or x.plural(i)
        x.put(i, n, ("بھیڑوں" if x.oblique(i + n - 1) else "بھیڑیں") if many else "بھیڑ")
        x.agree(i, FEM)
        fem_verbs(x, i)
    elif re.search(r"furry|fluffy|shaggy", en):
        n = 2 if nxt in ("والا", "والے", "والی") else 1
        x.put(i, n, "گھنے بالوں والا")


def _glazed(x, i, en):
    n = span(x, i, lambda w: w in ("والا", "والے", "والی"))
    if n == 1 and x.key(i + 1) in ("کی", "کے") and x.key(i + 2).startswith("غلاظ"):
        n = 4 if x.key(i + 3) in ("والا", "والے", "والی") else 3
    if x.key(i + 1) in ("کی", "کے") and x.key(i + 2) in ("چاشنی", "گلیز", "تہہ", "پرت"):
        x.put(i, 3, "چاشنی" if x.key(i + 2) == "چاشنی" else "گلیز")
    elif n > 1:
        x.put(i, n, "گلیزڈ")
    elif x.key(i + 1) in ("سے", "اور"):
        x.put(i, 1, "گلیز")


def _frosted(x, i, en):
    n = span(x, i, lambda w: w in ("ہوئے", "ہوا", "ہوئی"))
    head = x.key(i + n)
    if head == "سے":
        return x.put(i, n, "آئسنگ")
    if head == "پرانے":  # ٹھنڈے پرانے طرز کا ڈونٹ
        return x.put(i, n, "آئسنگ والا")
    if not re.match(r"ڈونٹ|ڈونٹس|کیک|کیکوں|بسکٹ|کپ|کوکی", head):
        return
    end = {"ا": "والا", "ی": "والی"}.get(x.key(i)[-1], "والے" if x.oblique(i + n) or x.plural(i) or head.endswith("س") else "والا")
    x.put(i, n, "آئسنگ " + end)


def _deer(x, i, en):
    n = span(x, i, lambda w: w in ("بھوسے", "بھور", "بھینسن"))
    if x.key(i) == "ہری" and x.key(i + 1) == "گھاس":
        return
    x.put(i, n, "ہرنوں" if x.key(i).endswith("وں") and x.oblique(i + n - 1) and x.key(i - 1) not in ("ایک", "مردہ") else "ہرن")


def _barn(x, i, en):
    n = span(x, i, lambda w: w in ("خانہ", "خانے", "گاہ"))
    x.put(i, n, "اصطبل" if re.search("horse|stable|pony", en) else "باڑے" if x.oblique(i + n - 1) else "باڑا")
    if x.oblique(i):
        x.agree(i, OBLIQUE)


def _court(x, i, en):
    tennis = "tennis" in en
    if x.key(i - 1) == "پس":
        x.t[i - 1] = "پچھلے"
    obl = x.oblique(i)
    x.put(i, 1, "کورٹ" if tennis else "صحن")
    x.agree(i, MASC, oblique=obl)


def _cauliflower(x, i, en):
    if x.key(i + 1).startswith("پھول") and not x.ends(i):
        x.put(i, 2, "پھول گوبھی")


@dataclass
class Rule:
    en: str           # what the English says
    means: str        # what the wrong Urdu word means
    right: str        # the correction
    cause: str        # likely cause: see CAUSES
    src: str          # regex on the lower-cased English
    not_src: str | None
    bad: str          # wrong Urdu words, alternatives separated by |
    good: str | None  # regex: right word already present, leave the caption alone
    fix: Callable[[str, str], str]


CAUSES = {
    "look-alike": "a real or invented Urdu word that looks or sounds like the right one",
    "other sense": "a correct translation of the English word in another sense, or of only part of it",
    "related thing": "a different thing of the same kind",
    "unclear": "no clear link",
}
G = r"زراف|زیراف|جراف|جیراف|ذراف"
BEAR = r"\bteddy|\bstuffed bears?|\bbears?\b"


def _g(words):
    """_giraffe at each wrong word, then the rest of the clause: زرافے گردن والے جانور, زرافے ... کھڑی ہیں."""
    base = each(words, _giraffe)
    clause = r"(?:(?! اور | جبکہ | جو | جس |[،۔]).)*?"

    def fix(text, en):
        t = re.sub(r"(زراف(?:ہ|ے)) (?:بھری )?گردن والے جانور", r"\1", base(text, en))
        t = re.sub(rf"(زرافے)(?! (?:کے|کی|کا|کو|سے|پر|نے|میں) )({clause}) (کھڑی|رہی)(?= ہیں)", lambda m: f"{m[1]}{m[2]} {m[3][:-1]}ے", t)
        return re.sub(r"زرافہ کھڑی(?= ہے)", "زرافہ کھڑا", t)
    return fix


RULES = [
    Rule("giraffe", "cumin", "زرافہ", "look-alike", r"\bgiraffes?\b", None, "زیرہ|زیرے|زیروں|زیرا", G, _g("زیرہ|زیرے|زیروں|زیرا")),
    Rule("giraffe", "zebra", "زرافہ", "related thing", r"\bgiraffes?\b", r"\bzebras?\b", "زیبرا|زیبراؤں|زیبراف|زیبروں|زیبرے|زیبراہ|زبرا|زبراؤں", G, _g("زیبرا|زیبراؤں|زیبراف|زیبروں|زیبرے|زیبراہ|زبرا|زبراؤں")),
    Rule("giraffe", "camel / cheetah / donkey", "زرافہ", "related thing", "giraffe", "camel|cheetah|leopard|donkey|ostrich", "اونٹ|اونٹوں|چیتا|چیتے|چیتوں|گدھا|گدھے|گدھوں", G, _g("اونٹ|اونٹوں|چیتا|چیتے|چیتوں|گدھا|گدھے|گدھوں")),
    Rule("racket", "rocket", "ریکٹ", "look-alike", r"\brac(ket|quet)s?\b|tennis", "rocket", "راکٹ|راکٹس|راکٹوں", None, mapping({"راکٹ": "ریکٹ", "راکٹس": "ریکٹس", "راکٹوں": "ریکٹوں"})),
    Rule("fire hydrant", "volcano", "فائر ہائیڈرنٹ", "other sense", r"\bhydrants?\b", None, r"آتش\s?فشاں", None, _hydrant),
    Rule("teddy bear / bear", "wolf", "ٹیڈی بیئر / ریچھ", "related thing", BEAR, r"wol(f|ves)", "بھیڑیا|بھیڑیے|بھیڑئے|بھیڑیوں|بھیڑئیے", None, teddy("بھیڑیا|بھیڑیے|بھیڑئے|بھیڑیوں|بھیڑئیے")),
    Rule("teddy bear", "locust", "ٹیڈی بیئر", "look-alike", r"\bteddy", None, "ٹڈی|ٹڈیاں|ٹڈیوں|ٹڈے", None, teddy("ٹڈی|ٹڈیاں|ٹڈیوں|ٹڈے")),
    Rule("stuffed toy / doll / teddy bear", "pit", "کھلونا / گڑیا / ٹیڈی بیئر", "look-alike", "doll|stuffed|teddy", r"\bpits?\b|hole|ditch", "گڑھے|گڈھے|گڑھیوں|گڑھا|گڈھا|گڈھوں|گڑھوں", None, each("گڑھے|گڈھے|گڑھیوں|گڑھا|گڈھا|گڈھوں|گڑھوں", _pit)),
    Rule("living room", "meeting / gathering / economy", "رہنے کا کمرہ", "other sense", r"living ?-?room|\bcouch|\bsofa", "meeting|conference|econom|gather", "اجلاس|معیشت|اجتماع", None, each("اجلاس|معیشت|اجتماع", _living_room)),
    Rule("sink", "slope / drown / washerman", "سنک", "other sense", r"\bsinks?\b", "sinking|drown|sunk|slope|hill|laund|wash(ing)? ?machine|washer", "ڈوب|ڈوبے|ڈوبی|ڈوبا|دھلوان|دھلاؤ|ڈھلوان|ڈھلان|دھوبی", "سنک|بیسن|سینک|ڈوب(ا|ی|ے)? (ہو|رہ|گ)", noun("ڈوب|ڈوبے|ڈوبی|ڈوبا|دھلوان|دھلاؤ|ڈھلوان|ڈھلان|دھوبی", "سنک", junk="گاہ|مل", was="f", now="m")),
    Rule("umbrella", "beehive / roof", "چھاتا", "look-alike", "umbrella", "roof|hive|ceiling|canop", "چھتے|چھتوں|چھتا", "چھتری|چھاتا|چھاتے|چھاتوں", mapping({"چھتا": "چھاتا", "چھتے": "چھاتے", "چھتوں": "چھاتوں"})),
    Rule("plate", "plank", "پلیٹ", "other sense", r"\bplates?\b", "board|plank|wood|tray|slab", "تختے|تختوں", "پلیٹ|طبق", mapping({"تختے": "پلیٹ", "تختوں": "پلیٹوں"}, was="m", now="f")),
    Rule("pole / post", "sourness / sour", "کھمبا", "look-alike", r"\bpoles?\b|\bposts?\b", "sour", "کھٹوں|کھٹائی|کھٹہ|کھٹے|کھٹا|کھٹائیوں", None, noun("کھٹوں|کھٹائی|کھٹہ|کھٹے|کھٹا|کھٹائیوں", "کھمبا", "کھمبے", "کھمبے", "کھمبوں", "کھٹوں|کھٹائیوں", was="f", now="m")),
    Rule("scissors", "raw / not a word", "قینچی", "look-alike", r"\bscissors?\b", r"\braw\b", "کچی|کچھی|کچیاں|کچیوں|کچھیاں|کچے|قیصی|قیصیاں|قیصیوں|مقصی|پڑیاں", r"قینچی|قیچی|مقص(?!ی)", each("کچی|کچھی|کچیاں|کچیوں|کچھیاں|کچے|قیصی|قیصیاں|قیصیوں|مقصی|پڑیاں", _scissors)),
    Rule("paddle / oar", "pinch / mat", "چپو", "look-alike", r"paddl|rowing|\brows\b|\boars?\b", r"\bmats?\b|carpet|ping|table", "چٹکی|چٹائی|چٹائیوں|چٹھے", None, each("چٹکی|چٹائی|چٹائیوں|چٹھے", _paddle)),
    Rule("barn / stall", "kiln / not a word", "باڑا / اصطبل", "look-alike", r"\bbarns?\b|\bstalls?\b|stables?\b", "kiln|corn", "بھٹہ|بھٹے|بھٹی|آہل|خاگا|خپانے|خاھن|آہٹہ|خلیانے|خلیانہ", None, each("بھٹہ|بھٹے|بھٹی|آہل|خاگا|خپانے|خاھن|آہٹہ|خلیانے|خلیانہ", _barn)),
    Rule("elephant trunk", "slanted", "سونڈ", "unclear", r"(?=.*trunk)(?=.*elephant)", "slant|diagonal", "ترچھے|ترچھا|ترچھی|ترچھوں", None, each("ترچھے|ترچھا|ترچھی|ترچھوں", _trunk)),
    Rule("pillow", "hand-span / not a word", "تکیہ", "look-alike", "pillow", None, "بالشت|بالشتیں|بالشتوں|بوسکیوں|بوسکی|بوسکیاں", None, noun("بالشت|بالشتیں|بالشتوں|بوسکیوں|بوسکی|بوسکیاں", "تکیہ", "تکیے", "تکیے", "تکیوں", "بالشتیں|بالشتوں|بوسکیوں|بوسکیاں", src_plural="pillows", was="f", now="m")),
    Rule("computer mouse", "rat", "ماؤس", "other sense", r"(?=.*\bmouse\b)(?=.*(computer|keyboard|laptop|desk|monitor|pad))", r"toy|\bcat\b|rat\b|\breal\b|cheese|animal|unusual|stuffed", "چوہا|چوہے|چوہوں", None, noun("چوہا|چوہے|چوہوں", "ماؤس")),
    Rule("sheepdog / furry / sheep", "wolf", "گلہ بان کتا / گھنے بالوں والا / بھیڑ", "look-alike", r"furry|fluffy|sheep|lamb", r"wol(f|ves)|teddy|bear", "بھیڑیا|بھیڑیے|بھیڑیوں|بھیڑئے|بھیڑئیے", None, each("بھیڑیا|بھیڑیے|بھیڑیوں|بھیڑئے|بھیڑئیے", _wolf)),
    Rule("nuts", "pit / not a word", "میوے", "unclear", r"\bnuts\b", "church|doughnut|donut", "گرجن|گڑھے", "میو", noun("گرجن|گڑھے", "میوے", "میووں", "میوے", "میووں")),
    Rule("strawberry", "watermelon / peach", "اسٹرابیری", "related thing", "strawberr", "melon|peach", "تربوز|آڑو", None, noun("تربوز|آڑو", "اسٹرابیری", None, "اسٹرابیریز", src_plural="strawberries", was="m", now="f")),
    Rule("bacon", "eggplant", "بیکن", "look-alike", "bacon", "eggplant", "بیگن|بینگن", None, noun("بیگن|بینگن", "بیکن")),
    Rule("cat", "goat", "بلی", "look-alike", r"\bcats?\b|kitten", "goat|sheep|animals", "بکری|بکریاں|بکریوں|بکرا", "بلی|بلا", mapping({"بکری": "بلی", "بکریاں": "بلیاں", "بکریوں": "بلیوں", "بکرا": "بلا"})),
    Rule("glazed (donut)", "glass", "گلیزڈ", "look-alike", r"glazed.*(donut|doughnut|pastr|bun)|(donut|doughnut).*glazed", "glass|window|case|display", "شیشے|شیشہ", None, each("شیشے|شیشہ", _glazed)),
    Rule("frosted (cake, donut)", "cold", "آئسنگ والا", "other sense", r"frosted.*(cake|donut|doughnut|cookie|pastr)|(cake|donut|doughnut).*frosted", r"cold|cool|\bice|snow|glass", "ٹھنڈے|ٹھنڈا|ٹھنڈی|منجمد", None, each("ٹھنڈے|ٹھنڈا|ٹھنڈی|منجمد", _frosted)),
    Rule("groom", "son-in-law", "دولہا", "related thing", r"\bgrooms?\b", None, "داماد", None, noun("داماد", "دولہا", "دولہے")),
    Rule("raft", "mat", "بیڑا", "other sense", r"\brafts?\b", r"\bmats?\b", "چٹائی|چٹائیوں", None, noun("چٹائی|چٹائیوں", "بیڑا", "بیڑے", "بیڑے", "بیڑوں", "چٹائیوں", was="f", now="m")),
    Rule("apron", "forehead", "ایپرن", "look-alike", r"\baprons?\b", None, "پیشانی", None, each("پیشانی", _apron)),
    Rule("shrimp", "crab", "جھینگا", "related thing", "shrimp|prawn", "crab", "کیکڑے|کیکڑا|کیکڑوں", None, mapping({"کیکڑا": "جھینگا", "کیکڑے": "جھینگے", "کیکڑوں": "جھینگوں"})),
    Rule("wicker", "acacia", "بید", "related thing", "wicker", None, "کیکر", None, noun("کیکر", "بید")),
    Rule("ostrich", "camel + salt", "شتر مرغ", "look-alike", "ostrich", "salt", "نمک", None, noun("نمک", "مرغ", junk="خورد|خوردہ|پوش|خٹ|خٹاک|سوار|خانے|والا")),
    Rule("napkin", "not a word", "نیپکن", "look-alike", "napkin", None, "روپڑا|روپڑے|روپمالی", None, noun("روپڑا|روپڑے|روپمالی", "نیپکن", junk="کپڑا")),
    Rule("courtyard / tennis court", "royal court / law court", "صحن / کورٹ", "other sense", "yard|tennis", None, "دربار|عدالت", None, each("دربار|عدالت", _court)),
    Rule("base (baseball)", "army base", "بیس", "other sense", r"(?=.*\bbases?\b)(?=.*(baseball|player|runner|slid|home|first|second|third))", "military|air|plane", "اڈوں|اڈے|اڈا", None, mapping({"اڈوں": "بیسز", "اڈے": "بیس", "اڈا": "بیس"})),
    Rule("deer", "green", "ہرن", "look-alike", r"\bdeers?\b", "green|lush", "ہری|ہریوں", "ہرن", each("ہری|ہریوں", _deer)),
    Rule("antelope / reindeer", "rhino", "ہرن", "related thing", "antelope|reindeer|gazelle|impala", "rhino", "گینڈا|گینڈے|گینڈوں", None, mapping({"گینڈا": "ہرن", "گینڈے": "ہرن", "گینڈوں": "ہرنوں"})),
    Rule("cauliflower", "black flower", "پھول گوبھی", "look-alike", "cauliflower", "black", "کالی|کالے", "گوبھی", each("کالی|کالے", _cauliflower)),
    Rule("duck", "not a word", "بطخ", "look-alike", r"\bducks?\b", None, "بتے|بچھیوں|بتوں", "بطخ", mapping({"بتے": "بطخیں", "بچھیوں": "بطخوں", "بتوں": "بطخوں"}, was="m", now="f")),
    Rule("bat", "son", "بلا", "look-alike", r"\bbats?\b", r"\bsons?\b|child|boy|kid|girl|daughter|father|mother|parent", "بیٹا", None, noun("بیٹا", "بلا", "بلے")),
    Rule("bear cub", "squirrel", "ریچھ", "related thing", "bear", "squirrel", "گلہری", None, noun("گلہری", "ریچھ", junk="بھالو|والا|والے")),
    Rule("oranges", "pomegranate", "مالٹا", "related thing", r"oranges?\b", "pomegr", "انار|اناروں", None, mapping({"انار": "مالٹے", "اناروں": "مالٹوں"})),
]


# Captions a rule cannot get right, corrected by hand (uid -> final text).
BY_HAND = {
    "391842:40e2c1c7": "زرافے احاطے کے اندر گھوم رہے ہیں۔",
    "227667:11cf070c": "زرافے ایک دوسرے کے قریب جنگلی علاقے میں گھوم رہے ہیں۔",
    "439692:32de863a": "چڑیا گھر میں کھڑے اور پتے کھاتے ہوئے زرافے۔",
    "402359:c389e270": "تین زرافے قدیم مصر کی تصویر کشی کے کچھ فن کے سامنے کھڑے ہیں۔",
    "216613:7917d96a": "ایک زرافہ کچی سڑک کو پار کر رہا ہے، پس منظر میں درخت اور جھاڑیاں ہیں۔",
    "416322:0862a0b0": "ایک عجیب شکل کا ماؤس کی بورڈ کے پاس رکھا ہے۔",
    "555871:7605e231": "ایک بھرا ہوا مینڈک کی بورڈ پر بیٹھا ہے اور ایک ماؤس پکڑے ہوئے ہے۔",
    "480656:b0549cbd": "ٹیڈی بیئر کتے کے ساتھ ٹیک لگا کر بیٹھا تھا۔",
    "9262:a47c57c2": "ایک گاری جس میں انگلیوں سے کھانے کی چیزیں شامل ہیں، جن میں سینڈوچ بھی ہیں اور اس کے ارد گرد ٹیڈی بیئر ہیں۔",
    "273190:d2d07cca": "ایک نوجوان بیس بال کا بلا گھما رہا ہے اور گیند کو مار رہا ہے۔",
    "143129:7e332b3a": "ایک شخص دو زرافوں کے قریب گھاس پر بیٹھا ہے۔",
    "250577:e1fa465e": "ایک تنہا زرافہ کھڑا ہے اور تصویر کے لیے جھانک رہا ہے۔",
    "59361:ad2a71bb": "زرافوں کا ایک خاندان چڑیاگھر کے احاطے میں کھڑا ہے۔",
    "261955:31699aa8": "دو زرافے کچھ چھوٹے درختوں سے پتے کھا رہے ہیں۔",
    "353662:1ad0c0e6": "تین زرافے ایک بڑے درخت کے قریب کھڑے ہیں۔",
    "183104:a68a2189": "دو زرافوں نے سر باہر نکالے اور اپنی تصویر کھنچوائی۔",
    "2342:e835c8e4": "دو زرافے باڑ کے اوپر سے اپنے سر باہر نکال رہے ہیں۔",
    "221915:2ba2043e": "ایک بہت اونچا زرافہ جس کے سر پر گٹھے ہیں، کھڑا ہے۔",
    "352445:61381db8": "ایک کرسمس کی کھڑکی کو چھٹیوں کے لیے ٹیڈی بیئر سے سجایا گیا ہے۔",
    "420721:e54b7fd8": "ایک بڑی گھنے بالوں والی بلی باتھ روم کی کارپٹ کھینچ رہی ہے۔",
    "453472:46f85b20": "ایک خاکستری اور گھنے بالوں والی بلی چھتری کے قریب لیٹی ہوئی ہے۔",
    "130188:f1331ebe": "ایک درجن باڑوں میں سے ایک میں زرافے اور دوسرے جانور چَر رہے ہیں۔",
    "179812:05040580": "ایک گاہک کے سامنے تازہ بنا ہوا جھینگا اور اسکیلپ پیزا رکھا ہے۔",
    "125438:8bf8cf92": "بڑی بڑی اسٹرابیریز اس پلیٹ کو سجا رہی ہیں جو کیک اور whipped کریم سے بھری ہوئی ہے۔",
    "305713:dd03aade": "تین جوڑے قینچی کپڑے پر رکھے ہوئے ہیں۔",
    "435543:674966b3": "ایک جوڑا سرخ اور سفید قینچی دھات کے ایک میز پر رکھی ہوئی ہے۔",
    "497484:e4e5363a": "ایک بڑا سفید ڈبہ جس میں ایک گلیزڈ ڈونٹ ہے۔",
    "557137:b22dd8ec": "یہ ایک اکیلے گلیزڈ ڈونٹ کی قریب سے لی گئی تصویر ہے۔",
    "327936:b8891c07": "دو ہاتھی ایک باڑے کے قریب ایک پرانے تنے کے ساتھ کھیل رہے ہیں۔",
    "483241:f7ad1959": "ایک ہاتھی کی سونڈ جو سرے پر تھوڑی سی مڑی ہوئی ہے۔",
    "19967:93452343": "دو لوگ مل کر اپنے آئسنگ والے، چھڑکاؤ والے ڈونٹس کو چھو رہے ہیں۔",
    "164901:0a8eb443": "ایک آدمی ایک لمبی سونڈ والے ہاتھی کے پاس کھڑا ہے۔",
    "369037:0a8eb443": "ایک آدمی ایک لمبی سونڈ والے ہاتھی کے پاس کھڑا ہے۔",
    "127167:3c9bacae": "میز پر کٹی ہوئی چیزیں اور قینچیاں رکھی ہوئی ہیں۔",
    "21903:cce35b83": "ایک آدمی دروازے کے قریب ایک ہاتھی کی سونڈ کی طرف ہاتھ بڑھا رہا ہے۔",
    "377368:165a48aa": "ایک سجا ہوا، آئسنگ والا ٹیڈی بیئر کی شکل کا کیک جو 30ویں سالگرہ کے لیے ہے۔",
    "93887:784e027a": "ایک بھیڑ ایک بڑے میدان میں کھڑی ہے اور ایک باڑ کو دیکھ رہی ہے۔",
    "427643:92277479": "اون والی ایک بالغ بھیڑ اور ایک جوان بھیڑ اینٹوں کی دیوار کے سائے میں کھڑی ہیں۔",
    "336577:dbf2beca": "ایک بھیڑ جو کائی سے ڈھکے ہوئے ایک درخت کے سامنے کھڑی ہے۔",
    "524476:bb8d8c32": "دو عورتیں غسل کے بعد ایک سفید اور گھنے بالوں والے جانور کو ڈرائر سے خشک کر رہی ہیں۔",
    "457976:95003aca": "گھنے بالوں والی دھاری دار گائیں برف میں چل رہی ہیں۔",
    "309404:5c753991": "ایک کیک جو سونے کی تختی پر ایک گھنے بالوں والے کتے کی شکل میں بنا ہوا ہے۔",
    "374023:17441952": "ایک بھیڑ گھاس والے باڑے میں بند ہے۔",
    "338134:2c62ded0": "ایک گھنے بالوں والی نارنجی اور سفید رنگ کی بلی ایک گلدان میں سو رہی ہے۔",
    "46927:a272b964": "ایک کھلونا بھیڑ میز کے پاس کھینچی ہوئی ایک جدید کرسی پر بیٹھی ہے۔",
    "525155:9b1c0745": "وہ آدمی جو کالی سویٹ شرٹ پہنے ہوئے ہے، ایک بھیڑ اٹھا کر لے جا رہا ہے۔",
    "519688:6d9001e6": "ایک عورت نے نیلی کوٹ پہنی ہوئی ہے اور وہ اپنے بازوؤں میں ایک گھنے بالوں والا جانور تھامے ہوئے ہے۔",
    "140583:cd7ba14a": "پہاڑوں میں ایک سڑک پر بھیڑوں کے ساتھ دو چرواہے چل رہے ہیں۔",
    "230593:3af82525": "لوگوں کے آتے ہوئے بطخیں اور ہنس راستے پر چل رہے ہیں۔",
    "307400:591ddd09": "بطخیں خاموش انتظار میں ہیں، ایسا لگتا ہے کہ وہ کچھ دیکھ رہی ہیں۔",
    "206235:82821984": "ایک معمر خاتون صحن میں کھڑی ہے اور اس کے چہرے پر بہت زیادہ الجھن کا تاثر ہے۔",
    "353938:33e01ee6": "مردوں کا ایک گروہ صحن میں دو بینچوں پر بیٹھا ہے۔",
    "236955:07cbb7b3": "ایک ڈبے میں کچھ بڑی گاجریں اور ایک ٹوکری میں کچھ اسٹرابیریز پڑی ہیں۔",
    "191068:d4f88934": "میز پر پیزا اور فرائز ہیں اور ایک عورت کے پاس موم بتیاں جلا کر بنائی گئی کیک اور کچھ اسٹرابیریز ہیں۔",
    "421596:dce504e9": "دو زرافے اور ایک شتر مرغ لمبی گھاس میں کھڑے ہیں۔",
    "421596:8e04dd35": "دو زرافے اور ایک شتر مرغ درختوں کے پاس گھاس والے میدان میں کھڑے ہیں۔",
    "255365:e25f70d4": "ایک شتر مرغ سامنے کھڑا ہے جبکہ پس منظر میں زرافے چارہ کھا رہے ہیں۔",
    "113787:88934028": "ایک زرافہ اور ایک شتر مرغ ریتلے علاقے میں کھڑے ہیں۔",
    "371295:a7b93a22": "بھرے ہوئے کتے کے بچوں کی ٹوکری ایک سرخ کیک فائر ہائیڈرنٹ کے پاس موجود ہے۔",
    "379130:30bc629e": "ایک بچہ زمین پر کھڑا ان گڑیاؤں کو دیکھ رہا ہے جو اس کے ہاتھ میں ہیں۔",
    "434996:d21368b8": "ایک چھوٹی بلی بھرے ہوئے کھلونوں کے ڈھیر میں سو رہی ہے۔",
    "442043:2324d436": "گاڑی پر کئی بھرے ہوئے جانور موجود ہیں۔",
    "295051:77b8f8ad": "ایک میز پر بھرے ہوئے کھلونوں کے قریب ایک بلی کی قریب سے لی گئی تصویر۔",
    "218863:ff07fa33": "کئی بھرے ہوئے کھلونے دیوار پر لٹکے ہوئے ہیں۔",
    "405451:07d39cd3": "ایک کمرہ جس میں بھرے ہوئے پتلے اور نوادرات ہیں جن سے ربن لٹکے ہوئے ہیں۔",
    "207925:100884a3": "ایک بیٹھک جس میں بہت سی کرسیاں ہیں اور ان پر گڑیاں اور گدے رکھے ہوئے ہیں۔",
}


def compiled():
    edge = r"(?<![\u0620-\u065F\u066E-\u06D3])(?:{})(?![\u0620-\u065F\u066E-\u06D3])"
    return [(r, re.compile(r.src), re.compile(r.not_src) if r.not_src else None, re.compile(edge.format(r.bad)),
             re.compile(r.good) if r.good else None) for r in RULES]


def matching(en: str, ur: str, rules) -> list[int]:
    """Indices of the rules that fire on one caption."""
    en, bare = en.lower(), strip_marks(ur)
    return [k for k, (_, src, no, bad, good) in enumerate(rules)
            if bad.search(bare) and src.search(en) and not (no and no.search(en)) and not (good and good.search(bare))]
