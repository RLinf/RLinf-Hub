# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multipart POST with retries, returning the raw response bytes."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import requests

_RETRY_STATUSES = {500, 502, 503, 504}


def post_multipart(
    url: str,
    fields: Mapping[str, Any],
    files: Mapping[str, tuple[str, bytes, str]],
    *,
    timeout_s: float,
    max_retries: int = 0,
    retry_backoff_s: float = 0.0,
) -> bytes:
    """POST ``fields`` as form fields and ``files`` as parts; return the body bytes.

    ``files`` maps a part name to ``(filename, content, content_type)``. Contents are
    bytes, not file objects, so a retry re-sends the same parts. 5xx responses and
    connection errors are retried with linear backoff. Proxies from the environment
    are ignored, as in RLinf's ``InferenceHTTPClient``.
    """
    for name, (_, content, _) in files.items():
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError(
                f"files[{name!r}] content must be bytes, got {type(content).__name__}"
            )
    data = {k: str(v) for k, v in fields.items()}
    attempts = max(0, int(max_retries)) + 1
    last_error = None
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(attempts):
            if attempt:
                time.sleep(retry_backoff_s * attempt)
            try:
                resp = session.post(
                    url, data=data, files=dict(files), timeout=timeout_s
                )
            except requests.ConnectionError as exc:
                last_error = exc
                continue
            if resp.status_code in _RETRY_STATUSES:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                continue
            if resp.status_code != 200:
                raise RuntimeError(
                    f"POST {url} failed: HTTP {resp.status_code}: {resp.text[:200]}"
                )
            return resp.content
    cause = last_error if isinstance(last_error, BaseException) else None
    raise RuntimeError(
        f"POST {url} failed after {attempts} attempt(s): {last_error}"
    ) from cause
