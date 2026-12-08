# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from scripts.checkpoint_conversion.numerical_tests_inkling2 import (
    check_decoder_parity,
    hf_config,
)
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.inkling2 import build_model_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_compiled_decoder_matches_hf() -> None:
    pytest.importorskip("transformers.models.inkling2")
    check_decoder_parity(
        build_model_config("debug-small", parallelism=ParallelismConfig()),
        hf_config("debug-small"),
        device="cuda",
    )
