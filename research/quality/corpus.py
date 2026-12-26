"""Build the frozen paired ASR corpus from existing FLEURS archives and the owner's synthetic test zip."""

from pathlib import Path
import hashlib
import io
import tarfile
import json
import zipfile
import numpy as np
from scipy.io import wavfile

# One recording per distinct TSV prompt, first listed speaker. No result-based selection.
GROUPS = {
    "nl_nl": [
        [1, 2, 3],
        [4, 5, 6],
        [8, 9],
        [12, 13, 16],
        [7, 14],
        [10, 17],
        [19, 21, 23],
        [25, 27],
    ],
    "en_us": [
        [1, 2, 3],
        [4, 5, 8],
        [9, 11, 12],
        [13, 14, 16],
        [17, 18, 20],
        [19, 22],
        [23, 26, 27],
        [24, 28],
    ],
}


def build(src, work, zipfile_path=None):
    work.mkdir(exist_ok=True, parents=True)
    clips = {}

    def put(key, lang, a, ref, split, ids=None):
        assert len(a) <= 480000
        name = work / (key + ".wav")
        wavfile.write(name, 16000, a.astype(np.float32))
        clips[key] = dict(
            language=lang,
            seconds=len(a) / 16000,
            reference=ref,
            source=ids or [],
            split=split,
            sha256=hashlib.sha256(name.read_bytes()).hexdigest(),
        )

    def read(b):
        rate, a = wavfile.read(io.BytesIO(b))
        assert rate == 16000 and a.ndim == 1
        if a.dtype == np.int16:
            a = a.astype(np.float32) / 32768
        assert np.max(np.abs(a)) <= 1.1
        return a

    put("silence", "nl", np.zeros(12 * 16000), "", "stress")
    if zipfile_path:
        with zipfile.ZipFile(zipfile_path) as z:
            b = z.read("dialogue.wav")
            assert (
                hashlib.sha256(b).hexdigest()
                == "c534a9a5f89c08be65ed60eb69af8493e1a686f2acece6970d138b5bd6716ad5"
            )
            a = read(b)
            reference = z.read("reference.txt")
            assert (
                hashlib.sha256(reference).hexdigest()
                == "dc5a9f377db295f4c5b16136143dd2bc16651ead7e0eabe9edb5590bc7daa0fe"
            )
            ref = reference.decode().strip()
            put("dialogue", "nl", a, ref, "domain")
            overlap = a[:-16000].copy()
            overlap[80000:96000] += a[96000:112000]
            overlap[96000:] = a[112000:]
            put("overlap", "nl", overlap, ref, "stress")
            put(
                "noise",
                "nl",
                a
                + np.random.default_rng(42).standard_normal(len(a)) * np.std(a) * 0.25,
                ref,
                "stress",
            )
    for locale, groups in GROUPS.items():
        lang = locale[:2]
        rows = {}
        for line in (src / (locale + "-test.tsv")).read_text().splitlines():
            r = line.split("\t")
            rows.setdefault(r[0], r)
        items = {i: list(rows.values())[i - 1] for g in groups for i in g}
        selected = {r[1] for r in items.values()}
        with tarfile.open(src / (locale + "-test.tar.gz"), "r|gz") as tar:
            audio = {
                t.name.split("/")[-1]: read(tar.extractfile(t).read())
                for t in tar
                if t.name.split("/")[-1] in selected
            }
        for j, group in enumerate(groups, 1):
            ids = [items[i][1] for i in group]
            pcm = np.concatenate([audio[k] for k in ids])
            put(
                lang + str(j),
                lang,
                pcm,
                " ".join(items[i][3] for i in group),
                "paired",
                ids,
            )
            if j <= 2:
                for k, i in enumerate(group):
                    r = items[i]
                    put(
                        lang + str(j) + "-" + str(k),
                        lang,
                        audio[r[1]],
                        r[3],
                        "single",
                        [r[1]],
                    )
    (work / "corpus.json").write_text(
        json.dumps(clips, indent=2, ensure_ascii=False) + "\n"
    )


def import_roleplay(work, archive):
    path = work / "corpus.json"
    corpus = json.loads(path.read_text())
    with zipfile.ZipFile(archive) as z:
        meta = z.read("new4.json")
        if (
            hashlib.sha256(meta).hexdigest()
            != "2ac125a38564cd08874d7fadbc9d1b4b548018ef2da3d127f40b07ccd08a1a89"
        ):
            raise ValueError("Unrecognized role-play manifest")
        notes = json.loads(meta)
        for k in ("gate", "cellar"):
            wav = z.read(k + ".wav")
            if hashlib.sha256(wav).hexdigest() != notes[k]["sha256"]:
                raise ValueError(k)
            rate, pcm = wavfile.read(io.BytesIO(wav))
            assert (
                rate == 16000
                and pcm.ndim == 1
                and pcm.dtype == np.int16
                and len(pcm) == round(16000 * notes[k]["seconds"])
            )
            (work / (k + ".wav")).write_bytes(wav)
            corpus[k] = notes[k]
    path.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("dialogue", type=Path, nargs="?")
    parser.add_argument("--roleplay", type=Path)
    parser.add_argument(
        "--add-only",
        action="store_true",
        help="Merge the roleplay archive into an existing corpus",
    )
    args = parser.parse_args()
    if not args.add_only:
        build(args.source, args.work, args.dialogue)
    if args.roleplay:
        import_roleplay(args.work, args.roleplay)
