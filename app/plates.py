from __future__ import annotations

import re

LETTERS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = set("0123456789")

TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B", "9": "G"}
TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
    "A": "4", "S": "5", "G": "6", "T": "7", "B": "8", "E": "8",
}

# L = letra, D = digito
PATTERNS = (
    ("mercosul", "LLLDLDD"),
    ("antiga", "LLLDDDD"),
)


def normalize(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def display_plate(text: str) -> str:
    """Formata a placa para exibição, sem alterar o valor normalizado.

    - Formato antigo (LLLDDDD): ``ABC-1234``
    - Mercosul (LLLDLDD): ``ABC1D23``
    - Outros: texto normalizado, sem separador
    """
    plate = normalize(text)
    if re.fullmatch(r"[A-Z]{3}[0-9]{4}", plate):
        return f"{plate[:3]}-{plate[3:]}"
    return plate


def _matches(text: str, pattern: str) -> bool:
    return all((c in LETTERS) if p == "L" else (c in DIGITS) for c, p in zip(text, pattern))


def format_br(text: str) -> tuple[str, str]:
    """Normaliza e tenta encaixar a leitura em um formato brasileiro.

    Só corrige caracteres ambíguos (0/O, 1/I, 5/S...) quando o texto bruto
    não bate com nenhum formato válido, escolhendo a correção mais barata.
    """
    raw = normalize(text)
    if len(raw) != 7:
        return raw, "outro"

    for name, pattern in PATTERNS:
        if _matches(raw, pattern):
            return raw, name

    best: tuple[int, str, str] | None = None
    for name, pattern in PATTERNS:
        chars: list[str] = []
        cost = 0
        for c, p in zip(raw, pattern):
            ok = (c in LETTERS) if p == "L" else (c in DIGITS)
            if ok:
                chars.append(c)
                continue
            table = TO_LETTER if p == "L" else TO_DIGIT
            fixed = table.get(c)
            if fixed is None:
                cost = 99
                break
            chars.append(fixed)
            cost += 1
        if cost < 99 and cost <= 1 and (best is None or cost < best[0]):
            best = (cost, "".join(chars), name)

    if best is None:
        return raw, "outro"
    return best[1], best[2]
