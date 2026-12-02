# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Self-contained SM103 inline-PTX helpers for Nvfp4MoeSmallM_Flash (CuTe DSL 4.8.0)."""

from __future__ import annotations

from functools import wraps

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Float64, Int32, Int64, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as nvvm

_BY_CONSTRAINT = {
    "r": (Int32, Uint32),
    "l": (Int64, Uint64),
    "h": (Uint16,),
    "f": (Float32,),
    "d": (Float64,),
}


def _operand(kind, value, loc, ip):
    if hasattr(value, "toint"):
        value = value.toint(loc=loc, ip=ip)
    accepted = _BY_CONSTRAINT[kind]
    if not isinstance(value, accepted):
        value = accepted[0](value)
    return value.ir_value(loc=loc, ip=ip)


def _emit(code, constraints, operands, result, side_effects, loc, ip):
    kinds = [c for c in constraints.split(",") if c and c[0] not in "=~"]
    if len(kinds) != len(operands):
        raise ValueError(f"asm operand count {len(operands)} != constraints {kinds}")
    values = [_operand(k, v, loc, ip) for k, v in zip(kinds, operands)]
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([t.mlir_type for t in result])
    else:
        ir_type = result.mlir_type
    out = llvm.inline_asm(
        ir_type,
        values,
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            t(llvm.extractvalue(t.mlir_type, out, [i], loc=loc, ip=ip))
            for i, t in enumerate(result)
        )
    return result(out)


def _decorator(result, side_effects, clobber):
    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res = rest[0] if rest else result
            if clobber:
                constraints = (
                    f"{constraints},~{{memory}}" if constraints else "~{memory}"
                )
            return _emit(code, constraints, tuple(operands), res, side_effects, loc, ip)

        return op

    return wrap


def ptx_op(result=None):
    return _decorator(result, True, True)


def ptx_arith(result):
    return _decorator(result, False, False)


def _imm_or_reg(value, index):
    return (str(value), ()) if isinstance(value, int) else (f"${index}", (value,))


# ---------------------------------------------------------------------------- PDL & Fences


@ptx_op()
def pdl_launch_dependents():
    return "griddepcontrol.launch_dependents;", "", ()


@ptx_op()
def pdl_wait():
    return "griddepcontrol.wait;", "", ()


@ptx_op()
def fence_proxy_async_shared_cta():
    return "fence.proxy.async.shared::cta;", "", ()


@ptx_op()
def fence_mbarrier_init_release_cluster():
    return "fence.mbarrier_init.release.cluster;", "", ()


@ptx_op()
def trap_if(flag):
    return "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p trap; }", "r", (Int32(flag),)


# ---------------------------------------------------------------------------- mbarrier


@ptx_op()
def mbarrier_init(bar, count):
    return "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r", (bar, Int32(count))


@ptx_op()
def mbarrier_arrive(bar, sem_scope=""):
    return f"mbarrier.arrive{sem_scope}.shared::cta.b64 _, [$0];", "r", (bar,)


@ptx_op()
def mbarrier_arrive_expect_tx(bar, tx_bytes, sem_scope=""):
    code = f"mbarrier.arrive.expect_tx{sem_scope}.shared::cta.b64 _, [$0], $1;"
    return code, "r,r", (bar, Int32(tx_bytes))


@ptx_op()
def mbarrier_arrive_remote(remote_bar):
    return (
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];",
        "r",
        (Uint32(remote_bar),),
    )


@ptx_op(Uint32)
def mbarrier_try_wait_parity(bar, parity, sem_scope=""):
    p, extra = _imm_or_reg(parity, 2)
    code = (
        "{ .reg .pred P; "
        f"mbarrier.try_wait.parity{sem_scope}.shared::cta.b64 P, [$1], {p}; "
        "selp.u32 $0, 1, 0, P; }"
    )
    constraints = "=r,r" + (",r" if extra else "")
    return code, constraints, (bar, *(Int32(v) for v in extra))


@cute.jit
def mbarrier_wait_parity(bar, parity, sem_scope: cutlass.Constexpr[str] = ""):
    done = mbarrier_try_wait_parity(bar, parity, sem_scope)
    while done == Uint32(0):
        done = mbarrier_try_wait_parity(bar, parity, sem_scope)


# ---------------------------------------------------------------------------- Bulk / TMA


@ptx_arith(Uint64)
def _createpolicy(priority):
    return f"createpolicy.fractional.L2::{priority}.b64 $0, 1.0;", "=l", ()


def l2_policy(priority: str):
    return _createpolicy(priority)


@ptx_op()
def bulk_copy_g2s(dst, src, size, bar, policy=None):
    base = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
    if policy is None:
        return f"{base} [$0], [$1], $2, [$3];", "r,l,r,r", (dst, src, Int32(size), bar)
    code = f"{base}.L2::cache_hint [$0], [$1], $2, [$3], $4;"
    return code, "r,l,r,r,l", (dst, src, Int32(size), bar, policy)


@ptx_op()
def tma_load_3d(dst, tmap, x, y, z, bar, policy):
    code = (
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
        ".mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1, {$2, $3, $4}], [$5], $6;"
    )
    return (
        code,
        "r,l,r,r,r,r,l",
        (dst, tmap, Int32(x), Int32(y), Int32(z), bar, Uint64(policy)),
    )


# ---------------------------------------------------------------------------- DSMEM & Loads/Stores


@ptx_arith(Uint32)
def mapa_shared_cluster(addr, rank):
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (addr, Int32(rank))


@ptx_op()
def st_async_v4_f32(remote, remote_bar, a, b, c, d):
    code = (
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$2, $3, $4, $5}, [$1];"
    )
    return (
        code,
        "r,r,f,f,f,f",
        (
            Uint32(remote),
            Uint32(remote_bar),
            Float32(a),
            Float32(b),
            Float32(c),
            Float32(d),
        ),
    )


@ptx_op(Float32)
def ld_cg_f32(address):
    return "ld.global.cg.f32 $0, [$1];", "=f,l", (Int64(address),)


@ptx_op(Float32)
def ld_nc_f32(address):
    return "ld.global.nc.f32 $0, [$1];", "=f,l", (Int64(address),)


@ptx_op(Uint16)
def ld_cg_u16(address):
    return "ld.global.cg.u16 $0, [$1];", "=h,l", (Int64(address),)


@ptx_op(Uint16)
def ld_nc_u16(address):
    return "ld.global.nc.u16 $0, [$1];", "=h,l", (Int64(address),)


@ptx_op(Int32)
def ld_cg_s32(address):
    return "ld.global.cg.s32 $0, [$1];", "=r,l", (Int64(address),)


@ptx_op((Float32, Float32, Float32, Float32))
def ld_cg_v4_f32(address):
    return (
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        (Int64(address),),
    )


@ptx_op((Uint32, Uint32, Uint32, Uint32))
def ld_cg_v4_u32(address):
    return (
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        (Int64(address),),
    )


@ptx_op((Uint32, Uint32))
def ld_cg_v2_u32(address):
    return (
        "ld.global.cg.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        (Int64(address),),
    )


@ptx_op()
def st_global_b32(address, word):
    return "st.global.b32 [$0], $1;", "l,r", (Int64(address), Uint32(word))


@ptx_op()
def st_global_b32f(address, value):
    return "st.global.b32 [$0], $1;", "l,f", (Int64(address), Float32(value))


@ptx_op()
def st_global_v2_u32(address, a, b):
    return (
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        (Int64(address), Uint32(a), Uint32(b)),
    )


@ptx_op()
def st_global_v4_u32(address, words):
    return (
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        (Int64(address), *words),
    )


@ptx_op()
def red_global_add_f32(address, value):
    return "red.global.add.f32 [$0], $1;", "l,f", (Int64(address), Float32(value))


@ptx_op()
def atom_or_shared(addr, bits):
    code = (
        "{ .reg .b64 a, g; .reg .b32 o; cvt.u64.u32 a, $0; cvta.shared.u64 g, a; "
        "atom.or.b32 o, [g], $1; }"
    )
    return code, "r,r", (Int32(addr), Uint32(bits))


@ptx_op((Float32, Float32, Float32, Float32))
def ld_shared_v4_f32(addr):
    return "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", (Int32(addr),)


@ptx_op(Float32)
def ld_shared_f32(addr):
    return "ld.shared.f32 $0, [$1];", "=f,r", (Int32(addr),)


@ptx_op(Uint32)
def ld_shared_u32(addr):
    return "ld.shared.u32 $0, [$1];", "=r,r", (Int32(addr),)


@ptx_op(Int32)
def ld_shared_s32(addr):
    return "ld.shared.s32 $0, [$1];", "=r,r", (Int32(addr),)


@ptx_op()
def st_shared_u32(addr, value):
    return "st.shared.u32 [$0], $1;", "r,r", (Int32(addr), Uint32(value))


@ptx_op()
def st_shared_f32(addr, value):
    return "st.shared.f32 [$0], $1;", "r,f", (Int32(addr), Float32(value))


@ptx_op()
def st_shared_b8(addr, value):
    return "st.shared.b8 [$0], $1;", "r,r", (Int32(addr), Uint32(value))


@ptx_op()
def st_shared_v4(addr, words):
    return (
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        (Int32(addr), *words),
    )


# ---------------------------------------------------------------------------- tcgen05


def idesc_nvf4(m: int, n: int) -> int:
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


def smem_desc(addr, lbo: int, sbo: int, layout: int) -> Uint64:
    static = (
        ((lbo & 0x3FFFF) >> 4) << 16
        | ((sbo & 0x3FFFF) >> 4) << 32
        | 1 << 46
        | layout << 61
    )
    return Uint64((Uint32(addr) & Uint32(0x3FFFF)) >> Uint32(4)) | Uint64(static)


def elect_leader() -> Int32:
    return Int32(nvvm.elect_sync())


_MMA_NVF4 = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
_CP_SF = "tcgen05.cp.cta_group::1.32x128b.warpx4"
_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"


def _burst(mmas, cps, block_scaled, idesc, second_group, commit):
    nm, nc = max(len(mmas), 1), max(len(cps), 1)
    lines = [
        "{",
        ".reg .pred e, e2, pf, pt, p0;",
        f".reg .b32 d<{nm}>, sa<{nm}>, sb<{nm}>;",
        f".reg .b64 a<{nm}>, b<{nm}>, c<{nc}>;",
        f".reg .b32 t<{nc}>, id;",
        f"mov.b32 id, {idesc};",
        "setp.ne.b32 e, $0, 0;",
        "setp.ne.b32 pf, $6, 0;",
        "setp.eq.b32 pt, 0, 0;",
        "setp.ne.b32 p0, 0, 0;",
    ]
    if second_group:
        lines.append("setp.ne.b32 e2, $7, 0; and.pred e2, e2, e;")
    for i, (_t, src, _g) in enumerate(cps):
        lines.append(f"add.u32 t{i}, $9, {_t}; add.s64 c{i}, $10, {src >> 4};")
    for i, (_t, _src, g) in enumerate(cps):
        lines.append(f"@{'e2' if g else 'e'} {_CP_SF} [t{i}], c{i};")
    for i, (d, a, b, sfa, sfb, acc, _g) in enumerate(mmas):
        lines.append(
            f"add.u32 d{i}, $1, {d}; add.s64 a{i}, $2, {a >> 4}; "
            f"add.s64 b{i}, $3, {b >> 4};"
        )
        if block_scaled:
            lines.append(f"add.u32 sa{i}, $4, {sfa}; add.u32 sb{i}, $5, {sfb};")
    for i, (d, a, b, sfa, sfb, acc, g) in enumerate(mmas):
        p = {"first": "pf", 1: "pt", 0: "p0"}[acc]
        gate = "e2" if g else "e"
        lines.append(
            f"@{gate} {_MMA_NVF4} [d{i}], a{i}, b{i}, id, [sa{i}], [sb{i}], {p};"
        )
    if commit:
        lines.append(f"@e {_COMMIT} [$8];")
    lines.append("}")
    return "\n".join(lines)


@ptx_op()
def tc_burst(
    lead,
    d,
    a,
    b,
    sfa,
    sfb,
    first,
    second,
    bar,
    cp_base,
    cp_desc,
    *,
    mmas=(),
    cps=(),
    block_scaled=True,
    idesc=0,
    commit=True,
):
    second_group = any(op[-1] for op in mmas) or any(op[-1] for op in cps)
    code = _burst(tuple(mmas), tuple(cps), block_scaled, idesc, second_group, commit)
    ops = (
        Int32(lead),
        Uint32(d),
        Uint64(a),
        Uint64(b),
        Uint32(sfa),
        Uint32(sfb),
        Int32(first),
        Int32(second),
        Uint32(bar),
        Uint32(cp_base),
        Uint64(cp_desc),
    )
    return code, "r,r,l,l,r,r,r,r,r,r,l", ops


@ptx_op()
def tc_commit(lead, bar):
    code = "{ .reg .pred e; setp.ne.b32 e, $0, 0; @e " + _COMMIT + " [$1]; }"
    return code, "r,r", (Int32(lead), Uint32(bar))


@ptx_op(tuple([Float32] * 8))
def _tmem_load4_pair(taddr_a, taddr_b, second):
    code = (
        "{ .reg .pred p; setp.ne.b32 p, $10, 0;\n"
        "mov.f32 $4, 0f00000000; mov.f32 $5, 0f00000000; "
        "mov.f32 $6, 0f00000000; mov.f32 $7, 0f00000000;\n"
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {$0, $1, $2, $3}, [$8];\n"
        "@p tcgen05.ld.sync.aligned.32x32b.x4.b32 {$4, $5, $6, $7}, [$9];\n"
        "tcgen05.wait::ld.sync.aligned; }"
    )
    return (
        code,
        ",".join(["=f"] * 8 + ["r", "r", "r"]),
        (Uint32(taddr_a), Uint32(taddr_b), Int32(second)),
    )


def tmem_load4_pair(taddr_a, taddr_b, second):
    v = _tmem_load4_pair(taddr_a, taddr_b, second)
    return v[:4], v[4:]


@ptx_op(tuple([Float32] * 32))
def tmem_load4x8(taddr, stride: int = 8):
    """Eight 32x32b.x4 TMEM loads (1024 output cols per CTA for H=4096), one wait."""
    lines = ["{", ".reg .b32 t<8>;"]
    for t in range(8):
        lines.append(f"add.u32 t{t}, $32, {stride * t};")
    for t in range(8):
        regs = ", ".join(f"${4 * t + j}" for j in range(4))
        lines.append(f"tcgen05.ld.sync.aligned.32x32b.x4.b32 {{{regs}}}, [t{t}];")
    lines.append("tcgen05.wait::ld.sync.aligned;")
    lines.append("}")
    return "\n".join(lines), ",".join(["=f"] * 32 + ["r"]), (Uint32(taddr),)


@ptx_op()
def tmem_alloc(dst, columns: int):
    code = (
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {columns};\n"
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
    )
    return code, "r", (Int32(dst),)


@ptx_op()
def tmem_free(taddr, columns: int):
    return (
        f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {columns};",
        "r",
        (Uint32(taddr),),
    )


def tc_fence_before():
    nvvm.tcgen05_fence("before_thread_sync")


def tc_fence_after():
    nvvm.tcgen05_fence("after_thread_sync")


# ---------------------------------------------------------------------------- Arithmetic & NVFP4


@ptx_arith(Float32)
def add_f32(a, b):
    return "add.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@ptx_arith(Float32)
def mul_f32(a, b):
    return "mul.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@ptx_arith(Float32)
def abs_f32(a):
    return "abs.f32 $0, $1;", "=f,f", (Float32(a),)


@ptx_arith(Float32)
def max_f32(a, b):
    return "max.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@ptx_arith(Float32)
def min_f32(a, b):
    return "min.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@ptx_arith(Float32)
def bf16_to_f32(bits):
    return "cvt.f32.bf16 $0, $1;", "=f,h", (Uint16(bits),)


@ptx_arith((Float32, Float32))
def bf16x2_unpack(word):
    code = (
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; "
        "cvt.f32.bf16 $0, l; cvt.f32.bf16 $1, h; }"
    )
    return code, "=f,=f,r", (Uint32(word),)


@ptx_arith(Uint32)
def cvt_rn_bf16x2_f32(lo, hi):
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(lo), Float32(hi))


@ptx_arith(Int32)
def popc(x):
    return "popc.b32 $0, $1;", "=r,r", (Uint32(x),)


@ptx_arith(Int32)
def fns(mask, base, offset):
    return (
        "fns.b32 $0, $1, $2, $3;",
        "=r,r,r,r",
        (Uint32(mask), Uint32(base), Int32(offset)),
    )


@ptx_arith(Uint32)
def e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7):
    code = (
        "{ .reg .b8 b0, b1, b2, b3; "
        "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; "
        "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; "
        "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; "
        "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7; "
        "mov.b32 $0, {b0, b1, b2, b3}; }"
    )
    return (
        code,
        "=r,f,f,f,f,f,f,f,f",
        tuple(Float32(v) for v in (v0, v1, v2, v3, v4, v5, v6, v7)),
    )


@ptx_arith((Float32, Uint32))
def nvfp4_block_scale(amax, gs):
    code = (
        "{ .reg .f32 r6, a, s, f, rg, q; .reg .b16 t, u; .reg .b32 h; .reg .pred z;\n"
        "mov.f32 r6, 0f40C00000; rcp.approx.ftz.f32 r6, r6;\n"
        "mul.f32 a, $2, r6; mul.f32 s, $3, a;\n"
        "cvt.rn.satfinite.e4m3x2.f32 t, s, s; and.b16 u, t, 255;\n"
        "cvt.rn.f16x2.e4m3x2 h, u; cvt.u16.u32 t, h; cvt.f32.f16 f, t;\n"
        "setp.eq.f32 z, f, 0f00000000;\n"
        "rcp.approx.ftz.f32 rg, $3; mul.f32 q, f, rg; rcp.approx.ftz.f32 q, q;\n"
        "selp.f32 $0, 0f00000000, q, z; cvt.u32.u16 $1, u; }"
    )
    return code, "=f,=r,f,f", (Float32(amax), Float32(gs))


@ptx_arith(Float32)
def silu_fast(g):
    code = (
        "{ .reg .f32 t, e, d; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 e, t; "
        "add.f32 d, e, 0f3F800000; div.rn.f32 $0, $1, d; }"
    )
    return code, "=f,f", (Float32(g),)


@ptx_arith(Float32)
def routing_sigmoid(x):
    code = (
        "{ .reg .f32 h,t; mul.ftz.f32 h,$1,0f3F000000; tanh.approx.f32 t,h; "
        "fma.rn.ftz.f32 $0,t,0f3F000000,0f3F000000; }"
    )
    return code, "=f,f", (Float32(x),)


@ptx_arith(Float32)
def routing_add(a, b):
    return "add.ftz.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@ptx_arith(Uint32)
def routing_key(score, bias):
    code = (
        "{ .reg .f32 s,t; .reg .b32 u,nu,pu; .reg .pred pn,pz,ps; "
        "add.ftz.f32 s,$1,$2; setp.nan.f32 pn,s,s; selp.f32 t,0fFF800000,s,pn; "
        "setp.eq.f32 pz,t,0f00000000; selp.b32 u,0,t,pz; not.b32 nu,u; "
        "or.b32 pu,u,0x80000000; setp.lt.s32 ps,u,0; selp.b32 $0,nu,pu,ps; }"
    )
    return code, "=r,f,f", (Float32(score), Float32(bias))


@ptx_arith(Float32)
def routing_weight(scale, score, total):
    code = (
        "{ .reg .f32 n,d,q; .reg .b16 h; mul.ftz.f32 n,$1,$2; "
        "add.ftz.f32 d,$3,0f1E3CE508; "
        "div.approx.ftz.f32 q,n,d; cvt.rn.bf16.f32 h,q; cvt.f32.bf16 $0,h; }"
    )
    return code, "=f,f,f,f", (Float32(scale), Float32(score), Float32(total))
