"""Checksums for Ukrainian company / personal tax codes and IBAN."""


def valid_edrpou(code: str) -> bool:
    if len(code) != 8 or not code.isascii() or not code.isdigit():
        return False
    digits = [int(c) for c in code]
    shifted = 30_000_000 < int(code) < 60_000_000
    weights = [7, 1, 2, 3, 4, 5, 6] if shifted else [1, 2, 3, 4, 5, 6, 7]
    check = sum(d * w for d, w in zip(digits, weights)) % 11
    if check == 10:
        check = sum(d * (w + 2) for d, w in zip(digits, weights)) % 11 % 10
    return check == digits[7]


def valid_rnokpp(code: str) -> bool:
    if len(code) != 10 or not code.isascii() or not code.isdigit():
        return False
    weights = [-1, 5, 7, 9, 4, 6, 10, 5, 7]
    return sum(int(c) * w for c, w in zip(code, weights)) % 11 % 10 == int(code[9])


def valid_tax_code(code: str) -> bool:
    if len(set(code)) == 1:  # 00000000 passes the checksum, but it is a placeholder
        return False
    return valid_edrpou(code) or valid_rnokpp(code)


def valid_iban_ua(iban: str) -> bool:
    if len(iban) != 29 or not iban.isascii() or not iban.startswith("UA") or not iban[2:].isdigit():
        return False
    # Move "UAkk" to the end; U=30, A=10.
    return int(iban[4:] + "3010" + iban[2:4]) % 97 == 1
