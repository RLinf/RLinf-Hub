# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Shared boundary checks for the GiGPO RLinf adapter."""

from gigpo.math import ContractError


def require(condition: bool, message: str) -> None:
    """Raise the project contract error when an external invariant is false."""
    if not condition:
        raise ContractError(message)
