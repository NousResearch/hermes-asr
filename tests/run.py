"""End-to-end checks of a built hermes-asr binary against real speech. Standard library only.

usage: python tests/run.py PATH_TO_BINARY [--all-packs]
"""
import array, gzip, hashlib, json, math, random, subprocess, sys, tempfile, time, unicodedata, urllib.request, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / ".models"
MANIFEST = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
URL = f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{MANIFEST['revision']}/models/"
PREFERRED = {"en": "en-ru-uk"}
BIN = Path(sys.argv[1]).resolve()
failures = []


def model(name: str) -> str:
    """The unpacked model file, downloaded and checked on first use."""
    target = MODELS / name.removesuffix(".gz")
    if not target.exists():
        MODELS.mkdir(exist_ok=True)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(URL + name, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        assert hashlib.sha256(data).hexdigest() == MANIFEST["files"][name]["sha256"], f"{name}: wrong checksum"
        target.write_bytes(gzip.decompress(data))
    return str(target)


def pack(language: str) -> str:
    packs = [n for n, row in MANIFEST["files"].items() if language in row.get("languages", ())]
    want = PREFERRED.get(language)
    return model(f"{want}.tzf.gz" if want else packs[0])


def run(*args: str, pcm: bytes = b"") -> subprocess.CompletedProcess:
    return subprocess.run([str(BIN), *args], input=pcm, capture_output=True, timeout=600)


def transcribe(pcm: bytes, language: str, *extra: str) -> dict:
    r = run("transcribe", "--model", pack(language), "--vad", model("silero_vad.onnx.gz"), "--language", language, *extra, pcm=pcm)
    assert r.returncode == 0, f"exit {r.returncode}: {r.stderr.decode(errors='replace')[:300]}"
    return json.loads(r.stdout.decode("utf-8"))


def letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum() or unicodedata.category(c).startswith("M"))


def error(ref: str, hyp: str) -> float:
    a, b = letters(ref), letters(hyp)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1] / max(len(a), 1)


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def s16(samples) -> bytes:
    a = array.array("h", (max(-32767, min(32767, int(s * 32767))) for s in samples))
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    version = run("--version")
    check("version", version.returncode == 0, version.stdout.decode().strip())
    clips = json.loads((ROOT / "tests/clips/clips.json").read_text(encoding="utf-8"))
    audio = spent = 0.0
    first = None
    for row in clips:
        with wave.open(str(ROOT / "tests/clips" / row["clip"])) as w:
            pcm = w.readframes(w.getnframes())
        pack(row["language"])
        start = time.perf_counter()
        out = transcribe(pcm, row["language"])
        took = time.perf_counter() - start
        audio, spent, first = audio + len(pcm) / 32000, spent + took, first or pcm
        got = error(row["reference"], out["text"])
        check(row["clip"], got <= row["limit"], f"{100 * got:.1f}% of letters wrong (limit {100 * row['limit']:.0f}%), {took:.2f}s  {out['text'][:60]}")
        if not row["clip"].startswith("nl-long"):
            r = run("detect", "--lid", model("tinylid.bin.gz"), "--vad", model("silero_vad.onnx.gz"), pcm=pcm)
            found = json.loads(r.stdout.decode("utf-8")) if r.returncode == 0 else {"language": r.stderr.decode()[:200]}
            check(f"detect {row['language']}", (found["language"] or "").split("-")[0] == row["language"].split("-")[0], json.dumps(found))
            check(f"speech heard in {row['clip']}", 1 < found.get("speech", 0) <= len(pcm) / 32000 + 0.1)
    print(f"speed: {audio / spent:.0f}x real time over {audio:.0f}s of audio", flush=True)
    check("faster than real time", spent < audio)

    rng = random.Random(1)
    quiet = {"silence": [0.0] * 48000, "noise": [rng.gauss(0, 0.05) for _ in range(80000)],
             "hum": [0.3 * math.sin(i * 0.05) for i in range(80000)], "nothing": [], "one sample": [0.1]}
    for name, samples in quiet.items():
        check(f"{name} gives no text", transcribe(s16(samples), "en")["text"] == "")
    check("odd byte count", transcribe(first + b"\0", "en")["text"] != "")
    with tempfile.TemporaryDirectory(prefix="hermes asr ünï 语音 ") as spaced:
        copy = Path(spaced) / "модель.tzf"
        copy.write_bytes(Path(pack("en")).read_bytes())
        r = run("transcribe", "--model", str(copy), "--vad", model("silero_vad.onnx.gz"), "--language", "en", pcm=first)
        check("spaces and non-Latin letters in a path", r.returncode == 0 and bool(json.loads(r.stdout.decode("utf-8"))["text"]))
        copy.write_bytes(copy.read_bytes()[:100_000])
        r = run("transcribe", "--model", str(copy), "--vad", model("silero_vad.onnx.gz"), "--language", "en", pcm=first)
        check("a truncated model fails", r.returncode != 0 and not r.stdout, r.stderr.decode(errors="replace").strip()[:100])
    r = run("transcribe", "--model", pack("en"), "--vad", model("silero_vad.onnx.gz"), "--language", "xx", pcm=first)
    check("an unknown language fails", r.returncode == 2 and not r.stdout)
    check("no arguments prints usage", run().returncode == 2)

    if "--all-packs" in sys.argv:
        for name, row in MANIFEST["files"].items():
            for language in row.get("languages", ()):
                r = run("transcribe", "--model", model(name), "--vad", model("silero_vad.onnx.gz"), "--language", language, pcm=first)
                check(f"{name} loads for {language}", r.returncode == 0, r.stderr.decode(errors="replace")[:120])
    print(f"\n{len(failures)} failed" + (": " + ", ".join(failures) if failures else ""))
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
