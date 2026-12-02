# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused 1-shot rotating-sentinel IPC (TP2/TP4) and MNNVL MCAST_1SHOT (TP8) AllReduce
with single-pass 4-stream mHC boundary and deferred FP32 MoE handoff."""
