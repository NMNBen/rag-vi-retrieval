"""Tách token cho BM25 ở mức âm tiết (syllable).

Tiếng Việt viết cách nhau theo âm tiết; đây là baseline đơn giản, không tách từ ghép.
Tách từ (pyvi/underthesea) có thể thử như một biến thể riêng trong thực nghiệm.
"""
import re
import unicodedata

TOKEN = re.compile(r'\w+', re.UNICODE)


def nfc(text):
    return unicodedata.normalize('NFC', text)


def tokenize(text):
    return TOKEN.findall(nfc(text).lower())


def strip_accents(text):
    """Bỏ dấu tiếng Việt: 'Điều chỉnh' -> 'Dieu chinh'."""
    decomposed = unicodedata.normalize('NFD', nfc(text))
    plain = ''.join(c for c in decomposed if unicodedata.category(c) != 'Mn')
    return unicodedata.normalize('NFC', plain.replace('đ', 'd').replace('Đ', 'D'))


def tokenize_no_accent(text):
    return tokenize(strip_accents(text))
