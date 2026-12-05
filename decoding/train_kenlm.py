import subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parent / "lm_data"
KENLM = Path.home() / "tools/kenlm/build/bin"

corpus = DATA / "corpus.txt"
arpa = DATA / "kannada_3gram.arpa"
binary = DATA / "kannada_3gram.binary"

assert corpus.is_file()

with corpus.open("rb") as src, arpa.open("wb") as dst:
    subprocess.run(
        [
            str(KENLM / "lmplz"),
            "-o", "3",
            "-S", "512M",
            "--discount_fallback"
        ],
        stdin=src,
        stdout=dst,
        check=True
    )

subprocess.run(
    [
        str(KENLM / "build_binary"),
        str(arpa),
        str(binary)
    ],
    check=True
)

assert arpa.stat().st_size > 0
assert binary.stat().st_size > 0

print("KenLM training: PASSED")
print("Binary model:", binary)