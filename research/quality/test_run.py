"""Small CPU-independent checks of the offline diagnostic decoder."""

import unittest
from types import SimpleNamespace
import numpy as np
from run import features, timestamp_mask, decode


class Samples(unittest.TestCase):
    def test_silence(self):
        mel = features(np.zeros(16000, dtype=np.float32))
        self.assertEqual(mel.shape, (1, 128, 3000))
        self.assertEqual(mel.dtype, np.float32)
        np.testing.assert_allclose(mel, -1.5, atol=1e-6)

    def test_stamp_pairs(self):
        cfg = {"no_timestamps_token_id": 8, "eos_token_id": 5}
        for prefix, allowed in [
            ([], [9, 10]),
            ([9], list(range(8))),
            ([9, 1, 10], [9, 10]),
        ]:
            logits = np.zeros(11)
            timestamp_mask(logits, prefix, cfg)
            self.assertEqual(np.where(np.isfinite(logits))[0].tolist(), allowed)

    def test_prefill(self):
        cfg = {
            "decoder_start_token_id": 6,
            "no_timestamps_token_id": 8,
            "eos_token_id": 5,
            "lang_to_id": {"<|nl|>": 7},
            "task_to_id": {"transcribe": 3},
            "suppress_tokens": [],
            "begin_suppress_tokens": [5],
        }
        prefix = []

        def run(_, batch):
            prefix.append(batch["input_ids"].tolist()[0])
            self.assertEqual(batch["use_cache_branch"].tolist(), [len(prefix) > 1])
            logits = np.zeros((1, 1, 12), np.float32)
            logits[0, 0, 1] = 1
            logits[0, 0, 5] = 2
            return [logits]

        model = SimpleNamespace(run=run, get_inputs=lambda: [], get_outputs=lambda: [])
        tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids))
        self.assertEqual(decode(model, None, "nl", tokenizer, cfg), ("[1]", 1))
        self.assertEqual(prefix, [[6, 7, 3, 8], [1]])


if __name__ == "__main__":
    unittest.main()
