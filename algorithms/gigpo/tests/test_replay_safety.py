# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public replay loader with tensor and executable pickle payloads."""

import os
import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from gigpo.scripts.online_alfworld import load_replay_batch


class ReplaySafetyTests(unittest.TestCase):
    def test_tensor_rows_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor_batch.pt"
            expected = {
                "input_ids": [torch.tensor([1, 2, 3])],
                "response_mask": [torch.tensor([False, True, True])],
                "idx_to_traj": [0],
            }
            torch.save(expected, path)
            loaded = load_replay_batch(path)
            self.assertTrue(
                torch.equal(loaded["input_ids"][0], expected["input_ids"][0])
            )
            self.assertTrue(
                torch.equal(loaded["response_mask"][0], expected["response_mask"][0])
            )
            self.assertEqual(loaded["idx_to_traj"], [0])

    def test_executable_pickle_is_rejected_without_running_it(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "must-not-be-created"

            class UnsafePayload:
                def __reduce__(self):
                    return os.mkdir, (str(marker),)

            path = Path(directory) / "actor_batch.pt"
            torch.save({"payload": UnsafePayload()}, path)
            with self.assertRaises(pickle.UnpicklingError):
                load_replay_batch(path)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
