"""A checker that is played: what it quotes depends on nothing but the answer and a seed."""

from hashlib import sha256


def quotes(answer: str, seed: int) -> list[str]:
    """Quote up to three pieces of the answer, for about one in four answers none."""
    found = []
    for number in range(3):
        digest = sha256(f"{seed}/{number}/{answer}".encode()).digest()
        if number == 0 and digest[0] < 64:
            return []
        if digest[1] < 128:
            start = int.from_bytes(digest[2:6], "big") % len(answer)
            piece = answer[start : start + 20 + digest[6]].strip()
            found.extend([piece] if len(piece) >= 20 else [])
    return found
