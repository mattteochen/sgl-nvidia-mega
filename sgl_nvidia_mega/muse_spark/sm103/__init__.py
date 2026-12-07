# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark GB300-only (sm_103) component set: ``verify_mk``, TensorRT-LLM's decode megakernel for the
one-request verify step (``trtllm_ab93b78``) ported from sm_107a to sm_103a, and its host runner.

``muse_spark.components.register_all`` imports these modules from here and registers them, in its load order, only on a
device of an architecture ``spec.COMPONENT_ISAS`` lists for this set (``components.SM103``).
"""
