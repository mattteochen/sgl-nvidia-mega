# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fixed geometry of GLM-5.3-Flash (Glm5Next) routed-expert layers on SM103."""

HIDDEN = 4096  # model hidden size (K of FC1, N of FC2)
NUM_EXPERTS = 288  # routed experts (9 warps x 32 lanes)
TOP_K = 8  # experts per token
ROUTED_SCALE = 2.5  # routed scaling factor
SWIGLU_LIMIT = 10.0  # asymmetric gate upper / symmetric up clamp
MOE_FLASH_MAX_M = 16  # default moe_flash dispatch ceiling (M <= 16)
MAX_ROWS = 32  # packed engine / oneshot_ar_mhc max tokens (M <= 32)
SUPPORTED_INTER = (256, 512, 1024)  # TP8=256 (q=4), TP4=512 (q=8), TP2=1024 (q=16)
