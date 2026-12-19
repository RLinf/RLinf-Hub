# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""TextWorld-compatible deterministic environment seed contract."""

import numpy as np
import pytest
from gigpo.runtime.seeds import derive_environment_seed


@pytest.mark.parametrize("base_seed", [0, 1, 42, 2**63 - 1])
def test_environment_seed_fits_numpy_randomstate_and_is_repeatable(base_seed):
    seed = derive_environment_seed(base_seed, "step", 3, "environment")
    repeated = derive_environment_seed(base_seed, "step", 3, "environment")
    assert 0 <= seed < 2**32
    assert seed == repeated
    first = np.random.RandomState(seed).randint(0, 2**31, size=4)
    second = np.random.RandomState(repeated).randint(0, 2**31, size=4)
    np.testing.assert_array_equal(first, second)


def test_environment_seed_remains_domain_separated():
    assert derive_environment_seed(7, "environment") != derive_environment_seed(
        7, "sampling"
    )
