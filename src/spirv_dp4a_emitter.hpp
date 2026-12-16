#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace n100 {

// ============================================================================
// Self-contained SPIR-V 1.6 Compute Shader Emitter for Intel Xe-LP DP4A INT8
// Emits spec-compliant binary SPIR-V using core OpSDot (4450) & OpSUDot (4452)
// with PackedVectorFormat4x8Bit (0) — zero external glslc/shaderc dependency!
// ============================================================================
class SpirvBuilder {
public:
    uint32_t next_id() { return id_counter_++; }

    static uint32_t pack_op(uint16_t op, uint16_t word_count) {
        return (static_cast<uint32_t>(word_count) << 16) | static_cast<uint32_t>(op);
    }

    static void append_op(std::vector<uint32_t> &buf, uint16_t op, std::initializer_list<uint32_t> words) {
        buf.push_back(pack_op(op, static_cast<uint16_t>(1 + words.size())));
        for (uint32_t w : words) buf.push_back(w);
    }

    static void append_string(std::vector<uint32_t> &buf, const std::string &s) {
        const std::size_t n = s.size() + 1;
        const std::size_t words = (n + 3) / 4;
        for (std::size_t w = 0; w < words; ++w) {
            uint32_t val = 0;
            for (std::size_t b = 0; b < 4; ++b) {
                const std::size_t idx = w * 4 + b;
                if (idx < s.size()) val |= static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (b * 8);
            }
            buf.push_back(val);
        }
    }

    std::vector<uint32_t> finalize() const {
        std::vector<uint32_t> out;
        out.reserve(5 + caps_.size() + entry_.size() + dec_.size() + types_.size() + code_.size());
        out.push_back(0x07230203U); // SPIR-V magic
        out.push_back(0x00010600U); // SPIR-V 1.6 (Vulkan 1.3/1.4 core)
        out.push_back(0x00000000U); // generator
        out.push_back(id_counter_); // bound
        out.push_back(0x00000000U); // schema
        out.insert(out.end(), caps_.begin(), caps_.end());
        out.insert(out.end(), entry_.begin(), entry_.end());
        out.insert(out.end(), dec_.begin(), dec_.end());
        out.insert(out.end(), types_.begin(), types_.end());
        out.insert(out.end(), code_.begin(), code_.end());
        return out;
    }

    std::vector<uint32_t> caps_;
    std::vector<uint32_t> entry_;
    std::vector<uint32_t> dec_;
    std::vector<uint32_t> types_;
    std::vector<uint32_t> code_;

private:
    uint32_t id_counter_ = 1;
};

namespace spv {
    constexpr uint16_t OpMemoryModel = 14;
    constexpr uint16_t OpEntryPoint = 15;
    constexpr uint16_t OpExecutionMode = 16;
    constexpr uint16_t OpCapability = 17;
    constexpr uint16_t OpTypeVoid = 19;
    constexpr uint16_t OpTypeBool = 20;
    constexpr uint16_t OpTypeInt = 21;
    constexpr uint16_t OpTypeVector = 23;
    constexpr uint16_t OpTypeArray = 28;
    constexpr uint16_t OpTypeRuntimeArray = 29;
    constexpr uint16_t OpTypeStruct = 30;
    constexpr uint16_t OpTypePointer = 32;
    constexpr uint16_t OpTypeFunction = 33;
    constexpr uint16_t OpConstant = 43;
    constexpr uint16_t OpFunction = 54;
    constexpr uint16_t OpFunctionEnd = 56;
    constexpr uint16_t OpVariable = 59;
    constexpr uint16_t OpLoad = 61;
    constexpr uint16_t OpStore = 62;
    constexpr uint16_t OpAccessChain = 65;
    constexpr uint16_t OpDecorate = 71;
    constexpr uint16_t OpMemberDecorate = 72;
    constexpr uint16_t OpCompositeExtract = 81;
    constexpr uint16_t OpIAdd = 128;
    constexpr uint16_t OpISub = 130;
    constexpr uint16_t OpIMul = 132;
    constexpr uint16_t OpLogicalAnd = 167;
    constexpr uint16_t OpULessThan = 176;
    constexpr uint16_t OpShiftRightLogical = 194;
    constexpr uint16_t OpBitwiseAnd = 199;
    constexpr uint16_t OpControlBarrier = 224;
    constexpr uint16_t OpLoopMerge = 246;
    constexpr uint16_t OpSelectionMerge = 247;
    constexpr uint16_t OpLabel = 248;
    constexpr uint16_t OpBranch = 249;
    constexpr uint16_t OpBranchConditional = 250;
    constexpr uint16_t OpReturn = 253;
    constexpr uint16_t OpSDot = 4450;
    constexpr uint16_t OpSUDot = 4452;

    constexpr uint32_t CapShader = 1;
    constexpr uint32_t CapDotProduct = 6019;
    constexpr uint32_t CapDotProductInput4x8BitPacked = 6018;

    constexpr uint32_t StorageInput = 1;
    constexpr uint32_t StorageWorkgroup = 4;
    constexpr uint32_t StorageFunction = 7;
    constexpr uint32_t StoragePushConstant = 9;
    constexpr uint32_t StorageStorageBuffer = 12;

    constexpr uint32_t DecBlock = 2;
    constexpr uint32_t DecArrayStride = 6;
    constexpr uint32_t DecBuiltIn = 11;
    constexpr uint32_t DecBinding = 33;
    constexpr uint32_t DecDescriptorSet = 34;
    constexpr uint32_t DecOffset = 35;

    constexpr uint32_t BuiltInWorkgroupId = 26;
    constexpr uint32_t BuiltInLocalInvocationId = 27;
    constexpr uint32_t BuiltInGlobalInvocationId = 28;
} // namespace spv

// ============================================================================
// Shader G1: Tiled SLM + Register-Blocked DP4A INT8 GEMM (OpSDot, W8A8)
// Computes Y[b, m] = sum_{k=0}^{K_v4-1} OpSDot(X[b, k], W[m, k], 4x8BitPacked)
// Workgroup: 16x16 threads (256 threads = 8 Intel Xe-LP SIMD32 subgroups).
// Each thread computes a 4x4 tile -> 64x64 output tile per workgroup!
// Shared Local Memory (SLM): W_s[64 * 8] + X_s[64 * 8] = 4 KiB/workgroup.
// PushConstants: {uint32_t M, uint32_t K_v4, uint32_t B}
// Bindings (set 0): 0 = W (u32[]), 1 = X (u32[]), 2 = Y (i32[])
// ============================================================================
inline std::vector<uint32_t> emit_spirv_dp4a_w8a8_tiled() {
    SpirvBuilder sb;

    // Capabilities & Memory Model
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapShader});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProduct});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProductInput4x8BitPacked});
    SpirvBuilder::append_op(sb.caps_, spv::OpMemoryModel, {0, 1}); // Logical, GLSL450

    // Core types
    const uint32_t t_void = sb.next_id();
    const uint32_t t_bool = sb.next_id();
    const uint32_t t_u32  = sb.next_id();
    const uint32_t t_i32  = sb.next_id();
    const uint32_t t_vu3  = sb.next_id();
    const uint32_t t_fn   = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeVoid, {t_void});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeBool, {t_bool});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_u32, 32, 0});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_i32, 32, 1});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeVector, {t_vu3, t_u32, 3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeFunction, {t_fn, t_void});

    // Constants
    auto add_u32 = [&](uint32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_u32, id, v});
        return id;
    };
    auto add_i32 = [&](int32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_i32, id, static_cast<uint32_t>(v)});
        return id;
    };

    const uint32_t c_u0 = add_u32(0), c_u1 = add_u32(1), c_u2 = add_u32(2), c_u3 = add_u32(3);
    const uint32_t c_u4 = add_u32(4), c_u8 = add_u32(8), c_u16 = add_u32(16), c_u64 = add_u32(64);
    const uint32_t c_u512 = add_u32(512);
    const uint32_t c_scope_wg = add_u32(2);
    const uint32_t c_sem_wg = add_u32(264); // AcquireRelease (8) | WorkgroupMemory (256)
    const uint32_t c_i0 = add_i32(0);

    // Storage buffer structs
    const uint32_t t_rta_u32 = sb.next_id();
    const uint32_t t_rta_i32 = sb.next_id();
    const uint32_t t_ssbo_u32 = sb.next_id();
    const uint32_t t_ssbo_i32 = sb.next_id();
    const uint32_t t_pc_struct = sb.next_id();
    const uint32_t t_slm_arr = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_u32, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_i32, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_u32, t_rta_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_i32, t_rta_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_pc_struct, t_u32, t_u32, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeArray, {t_slm_arr, t_u32, c_u512});

    // Pointer types
    const uint32_t tp_in_vu3   = sb.next_id();
    const uint32_t tp_ssbo_u32 = sb.next_id();
    const uint32_t tp_ssbo_i32 = sb.next_id();
    const uint32_t tp_sb_u32   = sb.next_id();
    const uint32_t tp_sb_i32   = sb.next_id();
    const uint32_t tp_pc_s     = sb.next_id();
    const uint32_t tp_pc_u32   = sb.next_id();
    const uint32_t tp_wg_arr   = sb.next_id();
    const uint32_t tp_wg_u32   = sb.next_id();
    const uint32_t tp_fn_u32   = sb.next_id();
    const uint32_t tp_fn_i32   = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_in_vu3,   spv::StorageInput, t_vu3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_u32, spv::StorageStorageBuffer, t_ssbo_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_i32, spv::StorageStorageBuffer, t_ssbo_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_sb_u32,   spv::StorageStorageBuffer, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_sb_i32,   spv::StorageStorageBuffer, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_pc_s,     spv::StoragePushConstant, t_pc_struct});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_pc_u32,   spv::StoragePushConstant, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_wg_arr,   spv::StorageWorkgroup, t_slm_arr});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_wg_u32,   spv::StorageWorkgroup, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_fn_u32,   spv::StorageFunction, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_fn_i32,   spv::StorageFunction, t_i32});

    // Global variables
    const uint32_t v_wgid = sb.next_id();
    const uint32_t v_lid  = sb.next_id();
    const uint32_t v_W    = sb.next_id();
    const uint32_t v_X    = sb.next_id();
    const uint32_t v_Y    = sb.next_id();
    const uint32_t v_pc   = sb.next_id();
    const uint32_t v_Ws   = sb.next_id();
    const uint32_t v_Xs   = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_in_vu3,   v_wgid, spv::StorageInput});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_in_vu3,   v_lid,  spv::StorageInput});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_W,    spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_X,    spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_i32, v_Y,    spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_pc_s,     v_pc,   spv::StoragePushConstant});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_wg_arr,   v_Ws,   spv::StorageWorkgroup});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_wg_arr,   v_Xs,   spv::StorageWorkgroup});

    // Decorations
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_u32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_i32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_u32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_i32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_u32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_i32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_pc_struct, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_struct, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_struct, 1, spv::DecOffset, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_struct, 2, spv::DecOffset, 8});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_wgid, spv::DecBuiltIn, spv::BuiltInWorkgroupId});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_lid,  spv::DecBuiltIn, spv::BuiltInLocalInvocationId});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_W, spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_W, spv::DecBinding, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_X, spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_X, spv::DecBinding, 1});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_Y, spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_Y, spv::DecBinding, 2});

    // Entry point (16x16x1)
    const uint32_t fn_main = sb.next_id();
    {
        std::vector<uint32_t> ep;
        ep.push_back(5); // GLCompute
        ep.push_back(fn_main);
        SpirvBuilder::append_string(ep, "main");
        ep.push_back(v_wgid);
        ep.push_back(v_lid);
        ep.push_back(v_W);
        ep.push_back(v_X);
        ep.push_back(v_Y);
        ep.push_back(v_pc);
        ep.push_back(v_Ws);
        ep.push_back(v_Xs);
        sb.entry_.push_back(SpirvBuilder::pack_op(spv::OpEntryPoint, static_cast<uint16_t>(1 + ep.size())));
        sb.entry_.insert(sb.entry_.end(), ep.begin(), ep.end());
    }
    SpirvBuilder::append_op(sb.entry_, spv::OpExecutionMode, {fn_main, 17, 16, 16, 1}); // LocalSize 16x16x1

    // Function body
    SpirvBuilder::append_op(sb.code_, spv::OpFunction, {t_void, fn_main, 0, t_fn});
    const uint32_t lbl_entry = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_entry});

    // Local variables (must be at start of entry block!)
    const uint32_t var_kt = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpVariable, {tp_fn_u32, var_kt, spv::StorageFunction});
    uint32_t var_acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            var_acc[i][j] = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpVariable, {tp_fn_i32, var_acc[i][j], spv::StorageFunction});
        }

    // Helpers
    auto u_add = [&](uint32_t a, uint32_t b) {
        const uint32_t r = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpIAdd, {t_u32, r, a, b});
        return r;
    };
    auto u_mul = [&](uint32_t a, uint32_t b) {
        const uint32_t r = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpIMul, {t_u32, r, a, b});
        return r;
    };
    auto u_lt = [&](uint32_t a, uint32_t b) {
        const uint32_t r = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpULessThan, {t_bool, r, a, b});
        return r;
    };
    auto ld_pc = [&](uint32_t idx_c) {
        const uint32_t ptr = sb.next_id(), val = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_pc_u32, ptr, v_pc, idx_c});
        SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, val, ptr});
        return val;
    };

    const uint32_t M    = ld_pc(c_u0);
    const uint32_t K_v4 = ld_pc(c_u1);
    const uint32_t B    = ld_pc(c_u2);

    const uint32_t wgid = sb.next_id(), lid = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_vu3, wgid, v_wgid});
    SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_vu3, lid,  v_lid});

    const uint32_t wg_x = sb.next_id(), wg_y = sb.next_id();
    const uint32_t lx   = sb.next_id(), ly   = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpCompositeExtract, {t_u32, wg_x, wgid, 0}); // M tile
    SpirvBuilder::append_op(sb.code_, spv::OpCompositeExtract, {t_u32, wg_y, wgid, 1}); // B tile
    SpirvBuilder::append_op(sb.code_, spv::OpCompositeExtract, {t_u32, lx,   lid,  0}); // 0..15 (M)
    SpirvBuilder::append_op(sb.code_, spv::OpCompositeExtract, {t_u32, ly,   lid,  1}); // 0..15 (B)

    const uint32_t tile_m0 = u_mul(wg_x, c_u64);
    const uint32_t tile_b0 = u_mul(wg_y, c_u64);
    // Flat thread id in 0..255: tid = ly * 16 + lx
    const uint32_t tid = u_add(u_mul(ly, c_u16), lx);
    // Each of 256 threads loads 2 elements of the 64x8 (= 512) SLM tiles!
    // Load slot 0: idx0 = tid (row0 = tid / 8 = tid >> 3, col0 = tid & 7)
    // Load slot 1: idx1 = tid + 256 (row1 = row0 + 32, col1 = col0)
    const uint32_t c_u7 = add_u32(7), c_u32 = add_u32(32), c_u256 = add_u32(256);
    const uint32_t slm_row0 = sb.next_id(), slm_col = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpShiftRightLogical, {t_u32, slm_row0, tid, c_u3});
    SpirvBuilder::append_op(sb.code_, spv::OpBitwiseAnd, {t_u32, slm_col, tid, c_u7});
    const uint32_t slm_row1 = u_add(slm_row0, c_u32);
    const uint32_t slm_idx0 = tid;
    const uint32_t slm_idx1 = u_add(tid, c_u256);

    const uint32_t gm0 = u_add(tile_m0, slm_row0);
    const uint32_t gm1 = u_add(tile_m0, slm_row1);
    const uint32_t gb0 = u_add(tile_b0, slm_row0);
    const uint32_t gb1 = u_add(tile_b0, slm_row1);

    // Precompute thread tile base offsets in entry block (dominates both loop body and exit!)
    const uint32_t lm_base = u_mul(lx, c_u4);
    const uint32_t lb_base = u_mul(ly, c_u4);
    const uint32_t c_u_arr[8] = {c_u0, c_u1, c_u2, c_u3, c_u4, add_u32(5), add_u32(6), c_u7};
    uint32_t w_row_off[4], x_row_off[4];
    for (int i = 0; i < 4; ++i) {
        w_row_off[i] = u_mul(u_add(lm_base, c_u_arr[i]), c_u8);
        x_row_off[i] = u_mul(u_add(lb_base, c_u_arr[i]), c_u8);
    }

    // Initialize 4x4 accumulators = 0
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_acc[i][j], c_i0});

    SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_kt, c_u0});

    // Main K-tile loop (kt = 0; kt < K_v4; kt += 8)
    const uint32_t lbl_head = sb.next_id();
    const uint32_t lbl_body = sb.next_id();
    const uint32_t lbl_cont = sb.next_id();
    const uint32_t lbl_exit = sb.next_id();

    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_head});
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_head});
    const uint32_t kt = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, kt, var_kt});
    const uint32_t cond_k = u_lt(kt, K_v4);
    SpirvBuilder::append_op(sb.code_, spv::OpLoopMerge, {lbl_exit, lbl_cont, 0});
    SpirvBuilder::append_op(sb.code_, spv::OpBranchConditional, {cond_k, lbl_body, lbl_exit});

    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_body});
    const uint32_t gk = u_add(kt, slm_col);

    // Safe bounded load into SLM helper
    auto load_to_slm = [&](uint32_t ssbo, uint32_t slm_var, uint32_t slm_i, uint32_t g_row, uint32_t limit_row) {
        const uint32_t in_b = u_lt(g_row, limit_row);
        const uint32_t l_then = sb.next_id(), l_else = sb.next_id(), l_merge = sb.next_id();
        const uint32_t sptr = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_wg_u32, sptr, slm_var, slm_i});
        SpirvBuilder::append_op(sb.code_, spv::OpSelectionMerge, {l_merge, 0});
        SpirvBuilder::append_op(sb.code_, spv::OpBranchConditional, {in_b, l_then, l_else});
        SpirvBuilder::append_op(sb.code_, spv::OpLabel, {l_then});
        const uint32_t gidx = u_add(u_mul(g_row, K_v4), gk);
        const uint32_t gptr = sb.next_id(), gval = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_sb_u32, gptr, ssbo, c_u0, gidx});
        SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, gval, gptr});
        SpirvBuilder::append_op(sb.code_, spv::OpStore, {sptr, gval});
        SpirvBuilder::append_op(sb.code_, spv::OpBranch, {l_merge});
        SpirvBuilder::append_op(sb.code_, spv::OpLabel, {l_else});
        SpirvBuilder::append_op(sb.code_, spv::OpStore, {sptr, c_u0});
        SpirvBuilder::append_op(sb.code_, spv::OpBranch, {l_merge});
        SpirvBuilder::append_op(sb.code_, spv::OpLabel, {l_merge});
    };

    load_to_slm(v_W, v_Ws, slm_idx0, gm0, M);
    load_to_slm(v_W, v_Ws, slm_idx1, gm1, M);
    load_to_slm(v_X, v_Xs, slm_idx0, gb0, B);
    load_to_slm(v_X, v_Xs, slm_idx1, gb1, B);

    SpirvBuilder::append_op(sb.code_, spv::OpControlBarrier, {c_scope_wg, c_scope_wg, c_sem_wg});

    // Fully unrolled k_inner = 0..7: 4x4 outer product using native OpSDot (DP4A)!
    for (int ki = 0; ki < 8; ++ki) {
        uint32_t wv[4], xv[4];
        for (int i = 0; i < 4; ++i) {
            const uint32_t wp = sb.next_id();
            wv[i] = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_wg_u32, wp, v_Ws, u_add(w_row_off[i], c_u_arr[ki])});
            SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, wv[i], wp});

            const uint32_t xp = sb.next_id();
            xv[i] = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_wg_u32, xp, v_Xs, u_add(x_row_off[i], c_u_arr[ki])});
            SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, xv[i], xp});
        }
        for (int bi = 0; bi < 4; ++bi) {
            for (int mi = 0; mi < 4; ++mi) {
                const uint32_t old_a = sb.next_id(), prod = sb.next_id(), new_a = sb.next_id();
                SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_i32, old_a, var_acc[bi][mi]});
                SpirvBuilder::append_op(sb.code_, spv::OpSDot, {t_i32, prod, xv[bi], wv[mi], 0}); // PackedVectorFormat4x8Bit
                SpirvBuilder::append_op(sb.code_, spv::OpIAdd, {t_i32, new_a, old_a, prod});
                SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_acc[bi][mi], new_a});
            }
        }
    }

    SpirvBuilder::append_op(sb.code_, spv::OpControlBarrier, {c_scope_wg, c_scope_wg, c_sem_wg});
    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_cont});

    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_cont});
    SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_kt, u_add(kt, c_u8)});
    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_head});

    // Exit: store 4x4 tile to Y[b, m]
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_exit});
    const uint32_t out_m0 = u_add(tile_m0, lm_base);
    const uint32_t out_b0 = u_add(tile_b0, lb_base);

    for (int bi = 0; bi < 4; ++bi) {
        const uint32_t gb = u_add(out_b0, c_u_arr[bi]);
        const uint32_t b_ok = u_lt(gb, B);
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t gm = u_add(out_m0, c_u_arr[mi]);
            const uint32_t m_ok = u_lt(gm, M);
            const uint32_t ok = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpLogicalAnd, {t_bool, ok, b_ok, m_ok});
            const uint32_t l_st = sb.next_id(), l_mg = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpSelectionMerge, {l_mg, 0});
            SpirvBuilder::append_op(sb.code_, spv::OpBranchConditional, {ok, l_st, l_mg});
            SpirvBuilder::append_op(sb.code_, spv::OpLabel, {l_st});
            const uint32_t val = sb.next_id(), yptr = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_i32, val, var_acc[bi][mi]});
            SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_sb_i32, yptr, v_Y, c_u0, u_add(u_mul(gb, M), gm)});
            SpirvBuilder::append_op(sb.code_, spv::OpStore, {yptr, val});
            SpirvBuilder::append_op(sb.code_, spv::OpBranch, {l_mg});
            SpirvBuilder::append_op(sb.code_, spv::OpLabel, {l_mg});
        }
    }

    SpirvBuilder::append_op(sb.code_, spv::OpReturn, {});
    SpirvBuilder::append_op(sb.code_, spv::OpFunctionEnd, {});
    return sb.finalize();
}

// ============================================================================
// Shader G2: 2.00 bpw Packed Ternary Unpack-in-Shader + OpSUDot (DP4A INT8)!
// Specialized for block verification (B_FIXED = 1, 2, 4, 6, 8, 16) on Xe-LP!
// W_packed layout: [K/16, M] uint32_t -> 100% coalesced 128B subgroup loads!
// Each uint32_t holds 16 ternary codes (w+1 in {0,1,2}):
//   plane 0 = p & 0x03030303, plane 1 = (p>>2) & 0x03030303, etc.
// Uses OpSUDot(x_s8, w_u8) and subtracts x_sum[b] once at store time!
// Bindings (set 0): 0 = W_packed (u32[]), 1 = X (u32[]), 2 = Y (i32[]), 3 = X_sum (i32[])
// PushConstants: {uint32_t M, uint32_t K_chunks16, uint32_t B_unused}
// ============================================================================
inline std::vector<uint32_t> emit_spirv_dp4a_w2a8_block(int B_FIXED) {
    SpirvBuilder sb;

    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapShader});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProduct});
    SpirvBuilder::append_op(sb.caps_, spv::OpCapability, {spv::CapDotProductInput4x8BitPacked});
    SpirvBuilder::append_op(sb.caps_, spv::OpMemoryModel, {0, 1});

    const uint32_t t_void = sb.next_id(), t_bool = sb.next_id();
    const uint32_t t_u32  = sb.next_id(), t_i32  = sb.next_id();
    const uint32_t t_vu3  = sb.next_id(), t_fn   = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeVoid, {t_void});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeBool, {t_bool});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_u32, 32, 0});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeInt, {t_i32, 32, 1});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeVector, {t_vu3, t_u32, 3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeFunction, {t_fn, t_void});

    auto add_u32 = [&](uint32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_u32, id, v});
        return id;
    };
    auto add_i32 = [&](int32_t v) {
        const uint32_t id = sb.next_id();
        SpirvBuilder::append_op(sb.types_, spv::OpConstant, {t_i32, id, static_cast<uint32_t>(v)});
        return id;
    };

    const uint32_t c_u0 = add_u32(0), c_u1 = add_u32(1), c_u2 = add_u32(2), c_u3 = add_u32(3);
    const uint32_t c_u4 = add_u32(4), c_u6 = add_u32(6);
    const uint32_t c_mask03 = add_u32(0x03030303U);
    const uint32_t c_i0 = add_i32(0);

    std::vector<uint32_t> c_b;
    for (int b = 0; b < B_FIXED; ++b) c_b.push_back(add_u32(static_cast<uint32_t>(b)));

    const uint32_t t_rta_u32 = sb.next_id(), t_rta_i32 = sb.next_id();
    const uint32_t t_ssbo_u32 = sb.next_id(), t_ssbo_i32 = sb.next_id();
    const uint32_t t_pc_struct = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_u32, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeRuntimeArray, {t_rta_i32, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_u32, t_rta_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_ssbo_i32, t_rta_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypeStruct, {t_pc_struct, t_u32, t_u32, t_u32});

    const uint32_t tp_in_vu3 = sb.next_id(), tp_ssbo_u32 = sb.next_id(), tp_ssbo_i32 = sb.next_id();
    const uint32_t tp_sb_u32 = sb.next_id(), tp_sb_i32 = sb.next_id();
    const uint32_t tp_pc_s = sb.next_id(), tp_pc_u32 = sb.next_id();
    const uint32_t tp_fn_u32 = sb.next_id(), tp_fn_i32 = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_in_vu3,   spv::StorageInput, t_vu3});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_u32, spv::StorageStorageBuffer, t_ssbo_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_ssbo_i32, spv::StorageStorageBuffer, t_ssbo_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_sb_u32,   spv::StorageStorageBuffer, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_sb_i32,   spv::StorageStorageBuffer, t_i32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_pc_s,     spv::StoragePushConstant, t_pc_struct});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_pc_u32,   spv::StoragePushConstant, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_fn_u32,   spv::StorageFunction, t_u32});
    SpirvBuilder::append_op(sb.types_, spv::OpTypePointer, {tp_fn_i32,   spv::StorageFunction, t_i32});

    const uint32_t v_gid = sb.next_id();
    const uint32_t v_W = sb.next_id(), v_X = sb.next_id(), v_Y = sb.next_id(), v_Xs = sb.next_id();
    const uint32_t v_pc = sb.next_id();

    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_in_vu3,   v_gid, spv::StorageInput});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_W,   spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_u32, v_X,   spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_i32, v_Y,   spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_ssbo_i32, v_Xs,  spv::StorageStorageBuffer});
    SpirvBuilder::append_op(sb.types_, spv::OpVariable, {tp_pc_s,     v_pc,  spv::StoragePushConstant});

    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_u32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_rta_i32, spv::DecArrayStride, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_u32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_ssbo_i32, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_u32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_ssbo_i32, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {t_pc_struct, spv::DecBlock});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_struct, 0, spv::DecOffset, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_struct, 1, spv::DecOffset, 4});
    SpirvBuilder::append_op(sb.dec_, spv::OpMemberDecorate, {t_pc_struct, 2, spv::DecOffset, 8});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_gid, spv::DecBuiltIn, spv::BuiltInGlobalInvocationId});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_W,  spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_W,  spv::DecBinding, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_X,  spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_X,  spv::DecBinding, 1});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_Y,  spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_Y,  spv::DecBinding, 2});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_Xs, spv::DecDescriptorSet, 0});
    SpirvBuilder::append_op(sb.dec_, spv::OpDecorate, {v_Xs, spv::DecBinding, 3});

    const uint32_t fn_main = sb.next_id();
    {
        std::vector<uint32_t> ep = {5, fn_main};
        SpirvBuilder::append_string(ep, "main");
        ep.push_back(v_gid); ep.push_back(v_W); ep.push_back(v_X);
        ep.push_back(v_Y); ep.push_back(v_Xs); ep.push_back(v_pc);
        sb.entry_.push_back(SpirvBuilder::pack_op(spv::OpEntryPoint, static_cast<uint16_t>(1 + ep.size())));
        sb.entry_.insert(sb.entry_.end(), ep.begin(), ep.end());
    }
    SpirvBuilder::append_op(sb.entry_, spv::OpExecutionMode, {fn_main, 17, 64, 1, 1}); // LocalSize 64x1x1

    SpirvBuilder::append_op(sb.code_, spv::OpFunction, {t_void, fn_main, 0, t_fn});
    const uint32_t lbl_entry = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_entry});

    const uint32_t var_c = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpVariable, {tp_fn_u32, var_c, spv::StorageFunction});
    std::vector<uint32_t> var_acc(static_cast<std::size_t>(B_FIXED));
    for (int b = 0; b < B_FIXED; ++b) {
        var_acc[b] = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpVariable, {tp_fn_i32, var_acc[b], spv::StorageFunction});
    }

    auto u_add = [&](uint32_t a, uint32_t b) { const uint32_t r = sb.next_id(); SpirvBuilder::append_op(sb.code_, spv::OpIAdd, {t_u32, r, a, b}); return r; };
    auto u_mul = [&](uint32_t a, uint32_t b) { const uint32_t r = sb.next_id(); SpirvBuilder::append_op(sb.code_, spv::OpIMul, {t_u32, r, a, b}); return r; };
    auto u_lt  = [&](uint32_t a, uint32_t b) { const uint32_t r = sb.next_id(); SpirvBuilder::append_op(sb.code_, spv::OpULessThan, {t_bool, r, a, b}); return r; };
    auto u_shr = [&](uint32_t a, uint32_t s) { const uint32_t r = sb.next_id(); SpirvBuilder::append_op(sb.code_, spv::OpShiftRightLogical, {t_u32, r, a, s}); return r; };
    auto u_and = [&](uint32_t a, uint32_t m) { const uint32_t r = sb.next_id(); SpirvBuilder::append_op(sb.code_, spv::OpBitwiseAnd, {t_u32, r, a, m}); return r; };
    auto ld_pc = [&](uint32_t idx_c) {
        const uint32_t ptr = sb.next_id(), val = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_pc_u32, ptr, v_pc, idx_c});
        SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, val, ptr});
        return val;
    };

    const uint32_t M = ld_pc(c_u0);
    const uint32_t K_c16 = ld_pc(c_u1); // K / 16
    const uint32_t K_v4 = u_mul(K_c16, c_u4);

    const uint32_t gid_v = sb.next_id(), row_m = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_vu3, gid_v, v_gid});
    SpirvBuilder::append_op(sb.code_, spv::OpCompositeExtract, {t_u32, row_m, gid_v, 0});

    // Guard row_m < M
    const uint32_t m_ok = u_lt(row_m, M);
    const uint32_t lbl_go = sb.next_id(), lbl_ret = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpSelectionMerge, {lbl_ret, 0});
    SpirvBuilder::append_op(sb.code_, spv::OpBranchConditional, {m_ok, lbl_go, lbl_ret});
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_go});

    for (int b = 0; b < B_FIXED; ++b)
        SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_acc[b], c_i0});
    SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_c, c_u0});

    const uint32_t lbl_h = sb.next_id(), lbl_b = sb.next_id(), lbl_ct = sb.next_id(), lbl_ex = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_h});
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_h});
    const uint32_t c_idx = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, c_idx, var_c});
    const uint32_t cond_c = u_lt(c_idx, K_c16);
    SpirvBuilder::append_op(sb.code_, spv::OpLoopMerge, {lbl_ex, lbl_ct, 0});
    SpirvBuilder::append_op(sb.code_, spv::OpBranchConditional, {cond_c, lbl_b, lbl_ex});

    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_b});
    // Coalesced load: W_packed[c_idx * M + row_m] -> 16 ternary weights!
    const uint32_t wptr = sb.next_id(), wp = sb.next_id();
    SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_sb_u32, wptr, v_W, c_u0, u_add(u_mul(c_idx, M), row_m)});
    SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, wp, wptr});

    // Unpack 4 planes (each 4 uint8 codes in {0, 1, 2}) in 3 shifts + 4 ANDs!
    const uint32_t w0 = u_and(wp, c_mask03);
    const uint32_t w1 = u_and(u_shr(wp, c_u2), c_mask03);
    const uint32_t w2 = u_and(u_shr(wp, c_u4), c_mask03);
    const uint32_t w3 = u_and(u_shr(wp, c_u6), c_mask03);
    const uint32_t w_planes[4] = {w0, w1, w2, w3};
    const uint32_t k_base = u_mul(c_idx, c_u4);
    const uint32_t p_off[4] = {c_u0, c_u1, c_u2, c_u3};

    for (int b = 0; b < B_FIXED; ++b) {
        const uint32_t x_row_base = u_add(u_mul(c_b[b], K_v4), k_base);
        uint32_t acc_cur = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_i32, acc_cur, var_acc[b]});
        for (int p = 0; p < 4; ++p) {
            const uint32_t xptr = sb.next_id(), xv = sb.next_id(), dot = sb.next_id(), acc_nxt = sb.next_id();
            SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_sb_u32, xptr, v_X, c_u0, u_add(x_row_base, p_off[p])});
            SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_u32, xv, xptr});
            // Values in w_planes[p] are in {0, 1, 2} (non-negative in signed int8 too!), so OpSDot is exact!
            SpirvBuilder::append_op(sb.code_, spv::OpSDot, {t_i32, dot, xv, w_planes[p], 0});
            SpirvBuilder::append_op(sb.code_, spv::OpIAdd, {t_i32, acc_nxt, acc_cur, dot});
            acc_cur = acc_nxt;
        }
        SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_acc[b], acc_cur});
    }

    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_ct});
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_ct});
    SpirvBuilder::append_op(sb.code_, spv::OpStore, {var_c, u_add(c_idx, c_u1)});
    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_h});

    // Exit loop: subtract x_sum[b] and store Y[b * M + row_m]
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_ex});
    for (int b = 0; b < B_FIXED; ++b) {
        const uint32_t a_val = sb.next_id(), sp = sb.next_id(), s_val = sb.next_id(), res = sb.next_id(), yp = sb.next_id();
        SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_i32, a_val, var_acc[b]});
        SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_sb_i32, sp, v_Xs, c_u0, c_b[b]});
        SpirvBuilder::append_op(sb.code_, spv::OpLoad, {t_i32, s_val, sp});
        SpirvBuilder::append_op(sb.code_, spv::OpISub, {t_i32, res, a_val, s_val});
        SpirvBuilder::append_op(sb.code_, spv::OpAccessChain, {tp_sb_i32, yp, v_Y, c_u0, u_add(u_mul(c_b[b], M), row_m)});
        SpirvBuilder::append_op(sb.code_, spv::OpStore, {yp, res});
    }

    SpirvBuilder::append_op(sb.code_, spv::OpBranch, {lbl_ret});
    SpirvBuilder::append_op(sb.code_, spv::OpLabel, {lbl_ret});
    SpirvBuilder::append_op(sb.code_, spv::OpReturn, {});
    SpirvBuilder::append_op(sb.code_, spv::OpFunctionEnd, {});
    return sb.finalize();
}

} // namespace n100
