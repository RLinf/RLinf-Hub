# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""CPU lifecycle contract against actual native WorkerGroup objects.

No Ray cluster is launched here; distributed resource release remains a separate
runtime check. Error injection patches only one method on a real empty group.
"""

import unittest
from unittest.mock import patch

from gigpo.scripts.online_alfworld import close_worker_groups
from rlinf.scheduler import Worker
from rlinf.scheduler.worker.worker_group import WorkerGroup


class WorkerCleanupTests(unittest.TestCase):
    def test_native_group_close_is_repeatable(self):
        group = WorkerGroup(Worker, (), {})
        self.assertEqual(close_worker_groups((("actor", group),)), [])
        self.assertEqual(close_worker_groups((("actor", group),)), [])
        self.assertEqual(group.worker_info_list, [])
        self.assertIsNone(group._cluster)

    def test_one_failure_does_not_skip_the_other_group(self):
        rollout = WorkerGroup(Worker, (), {})
        actor = WorkerGroup(Worker, (), {})
        with (
            patch.object(rollout, "_close", side_effect=RuntimeError("cleanup failed")),
            patch.object(actor, "_close", wraps=actor._close) as close_actor,
        ):
            errors = close_worker_groups(
                (("rollout", rollout), ("actor", actor), ("absent", None))
            )
        close_actor.assert_called_once_with()
        self.assertEqual(
            errors,
            [
                {
                    "worker_group": "rollout",
                    "exception_type": "RuntimeError",
                    "message": "cleanup failed",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
