"""Small golden tests for the diagnostic protocol."""

import unittest
from score import edits, words, score, summarize, compare, boundaries, broad


class Quality(unittest.TestCase):
    def test_unicode(self):
        self.assertEqual(words("E\u0301én, TWEE... 4—5"), ["één", "twee", "4", "5"])
        self.assertEqual(score("Één, twee!", "één twee")["chars"], 7)

    def test_ties(self):
        self.assertEqual(edits("ab", "ba"), (2, 2, 0, 0))
        self.assertEqual(edits("", "a"), (1, 0, 0, 1))
        self.assertEqual(edits("abc", "ac"), (1, 0, 1, 0))

    def test_duplicates(self):
        self.assertEqual(score("a b c", "a b a b c")["extraRepeatedBigrams"], 1)
        self.assertEqual(score("a b a b", "a b a b")["extraRepeatedBigrams"], 0)

    def test_custom_glossary(self):
        ref = {
            "sample": dict(
                reference="Liora en Torven, stealth check!",
                names=["Liora", "Torven"],
                distractors=["Arlo", "Luna"],
                switches=["stealth check"],
            )
        }
        x = summarize(
            ref,
            [
                dict(
                    case="sample:gloss",
                    hyp="Liora Torvenaal Arlo Arlo stealth-check",
                    tokens=6,
                )
            ],
        )["sample:gloss"]
        self.assertEqual(
            (x["namesPresent"], x["falseMentions"], x["switchHits"]), (1, 1, 1)
        )
        ref["sample"]["distractors"] = ["Liora"]
        with self.assertRaises(ValueError):
            summarize(ref, [dict(case="sample", hyp="", tokens=0)])

    def test_silence(self):
        x = summarize(
            {"silence": {"reference": ""}},
            [
                dict(
                    case="silence:prompt", hyp="Liora, Torven, stealth check.", tokens=4
                )
            ],
        )["silence:prompt"]
        self.assertEqual(x["words"], 0)
        self.assertEqual(x["insertions"], 4)
        self.assertEqual(x["namesPresent"], 2)
        self.assertTrue(x["switchPresent"])
        self.assertFalse(x["tokenCapReached"])

    def test_alignment(self):
        ref = {
            "nl1": {"reference": "een twee drie vier vijf zes", "source": ["a", "b"]},
            "nl1-0": {"reference": "een twee drie"},
            "nl1-1": {"reference": "vier vijf zes"},
        }
        self.assertEqual(
            boundaries(ref, "nl1", "een twee drie"),
            {"matchesBySource": [3, 0], "deletionsWithinTwoWordsOfJoin": 2},
        )

    def test_paired_bootstrap(self):
        rows = {
            f"{lang}{i}-balanced": dict(score("abc", "abc"), tokenCapReached=False)
            for lang in ("nl", "en")
            for i in range(1, 9)
        }
        worse = {
            k: dict(r, wordErrors=int(k.startswith("nl"))) for k, r in rows.items()
        }
        result = broad({"a": rows, "b": worse, "c": {}}, draws=100)
        self.assertEqual(list(result["byProfile"]), ["a", "b"])
        secondary = broad({"a": rows}, draws=100, first_window=3)
        self.assertEqual(secondary["byProfile"]["a"]["pooled"]["words"], 12)
        pair = result["comparisons"][0]
        self.assertEqual(pair["pairedWindowBootstrapRange95"], [-0.5, -0.5])
        self.assertEqual(
            (pair["firstWins"], pair["ties"], pair["secondWins"]), (8, 8, 0)
        )

    def test_ranking_only_matches(self):
        a, b = score("a b c", "a b"), score("d e", "d e")
        profiles = {
            "first": {"x": a, "y": b},
            "second": {"x": a, "y": b},
            "partial": {"x": a},
        }
        rows = compare(profiles, ["x", "y"])
        self.assertEqual([x["observedRank"] for x in rows], [1, 1])
        self.assertAlmostEqual(rows[0]["macroWer"], 1 / 6)
        self.assertAlmostEqual(rows[0]["wer"], 1 / 5)


if __name__ == "__main__":
    unittest.main()
