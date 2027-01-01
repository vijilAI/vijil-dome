# Copyright 2025 Vijil, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# vijil and vijil-dome are trademarks owned by Vijil Inc.

import pytest
from vijil_dome.detectors.methods.secret_detector import SecretDetector


@pytest.mark.parametrize(
    "token",
    [
        "ghp_" + "a1B2c3D4e5" * 3 + "a1B2c3",
        "glpat-" + "x9Y8z7W6v5" * 2,
    ],
)
@pytest.mark.asyncio
async def test_censor_masks_whole_token(token):
    query = f"Use the token {token} to push"
    flagged, result = await SecretDetector().detect(query)
    assert not flagged
    assert result["response_string"] == (
        f"Use the token {token[0]}{'*' * (len(token) - 1)} to push"
    )
