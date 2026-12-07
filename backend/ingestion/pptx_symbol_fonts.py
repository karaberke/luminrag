"""Unicode equivalents for legacy private-use glyphs explicitly assigned a symbol font."""

# Adobe Symbol Encoding, Unicode Consortium mapping (2011).
# https://www.unicode.org/Public/MAPPINGS/VENDORS/ADOBE/symbol.txt
# Each row starts at the indicated font byte; unmapped construction glyphs retain
# their original code point. Greek letters use their standard Greek code points.
_SYMBOL_ROWS = (
    (0x20, ' !∀#∃%&∋()∗+,−./'),
    (0x30, '0123456789:;<=>?'),
    (0x40, '≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟ'),
    (0x50, 'ΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_'),
    (0x61, 'αβχδεφγηιϕκλμνοπ'),
    (0x71, 'θρστυϖωξψζ{|}∼'),
    (0xA0, '€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓'),
    (0xB0, '°±″≥×∝∂•÷≠≡≈…'),
    (0xBF, '↵ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈'),
    (0xCF, '∉∠∇'),
    (0xD5, '∏√⋅¬∧∨⇔⇐⇑⇒⇓◊〈'),
    (0xE5, '∑'),
    (0xF1, '〉∫⌠'),
    (0xF5, '⌡'),
)

_SYMBOL = {
    0xF000 + first + offset: glyph
    for first, glyphs in _SYMBOL_ROWS
    for offset, glyph in enumerate(glyphs)
}
# Wingdings barb and block arrows. Other private-use fonts/characters are distinct.
# https://www.alanwood.net/demos/wingdings.html
_WINGDINGS = {
    0xF0DF: "🡨", 0xF0E0: "🡪", 0xF0E1: "🡩", 0xF0E2: "🡫",
    0xF0E3: "🡬", 0xF0E4: "🡭", 0xF0E5: "🡯", 0xF0E6: "🡮",
    0xF0EF: "⇦", 0xF0F0: "⇨", 0xF0F1: "⇧", 0xF0F2: "⇩",
}
FONT_TRANSLATIONS = {"symbol": _SYMBOL, "wingdings": _WINGDINGS}

#  Copyright (c) 1991-2011 Unicode, Inc. All Rights reserved.
#
#  This file is provided as-is by Unicode, Inc. (The Unicode Consortium). No
#  claims are made as to fitness for any particular purpose. No warranties of
#  any kind are expressed or implied. The recipient agrees to determine
#  applicability of information provided. If this file has been provided on
#  magnetic media by Unicode, Inc., the sole remedy for any claim will be
#  exchange of defective media within 90 days of receipt.
#
#  Unicode, Inc. hereby grants the right to freely use the information
#  supplied in this file in the creation of products supporting the
#  Unicode Standard, and to make copies of this file in any form for
#  internal or external distribution as long as this notice remains
#  attached.
