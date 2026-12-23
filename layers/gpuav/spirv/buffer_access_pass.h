/* Copyright (c) 2026 The Khronos Group Inc.
 * Copyright (c) 2026 Valve Corporation
 * Copyright (c) 2026 LunarG, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <memory>
#include "buffer_access_program.h"
#include "pass.h"

namespace gpuav {
namespace spirv {

// CLAUDE_COMMENT
// Does not modify the shader, only extracts from it what is needed to compute the offsets of UBO/SSBO accesses.
// The result is a BufferAccessProgram, used by a validation shader (buffer_access.comp) prior to running the application shader.
//
// Function calls are inlined, and all values are split in 32-bit scalars.
class BufferAccessPass : public Pass {
  public:
    BufferAccessPass(Module& module);
    const char* Name() const final { return "BufferAccessPass"; }

    bool Instrument() final;
    void PrintDebugInfo() const final;

  private:
    using Operand = BufferAccessProgramBuilder::Operand;
    // CLAUDE_COMMENT One operand per 32-bit scalar. Example, mat2 has 4. Empty if there are too many of them.
    using Value = std::vector<Operand>;

    struct Pointer {
        enum Kind { Unknown, Slots, Buffer, PushConstant, BuiltIn };
        Kind kind = Unknown;
        uint32_t type_id = 0;

        // CLAUDE_COMMENT In bytes for Buffer/PushConstant, in scalars for the others
        uint32_t constant_offset = 0;
        Operand offset = {};

        // CLAUDE_COMMENT Slots
        uint32_t first_slot = 0;
        uint32_t slot_count = 0;

        // CLAUDE_COMMENT BuiltIn
        uint32_t built_in = 0;

        // CLAUDE_COMMENT Buffer
        uint32_t buffer = 0;
        Operand desc_index = {};
        bool is_descriptor_array = false;  // CLAUDE_COMMENT next index is the descriptor index
        bool is_checked = false;
        bool has_access_chain = false;

        // CLAUDE_COMMENT Set once going through the struct member holding the matrix
        uint32_t matrix_stride = 0;
        bool col_major = false;
        bool in_matrix = false;
    };

    struct MemberLayout {
        uint32_t offset = 0;
        uint32_t matrix_stride = 0;
        bool col_major = false;
    };

    // CLAUDE_COMMENT Function being inlined
    struct Frame {
        vvl::unordered_map<uint32_t, Value> values;
        vvl::unordered_map<uint32_t, Pointer> pointers;
        // CLAUDE_COMMENT SPIR-V label => first/last block it was turned into
        vvl::unordered_map<uint32_t, uint32_t> first_blocks;
        vvl::unordered_map<uint32_t, uint32_t> last_blocks;
        struct Phi {
            const Instruction* inst;
            uint32_t first_slot;
            uint32_t slot_count;
        };
        std::vector<Phi> phis;

        const Function* function = nullptr;
        bool is_entry_point = false;
        uint32_t return_block = 0;
        uint32_t return_slot = 0;
        uint32_t return_slot_count = 0;
    };

    bool HasBufferToCheck() const;
    void FindLocalSize(BufferAccessProgram& program) const;

    void AddFunction(Frame& frame);
    void AddInstruction(Frame& frame, const Instruction& inst);
    void AddTerminator(Frame& frame, const Instruction& inst);
    void AddFunctionCall(Frame& frame, const Instruction& inst);
    void AddAccessChain(Frame& frame, const Instruction& inst);
    Value AddBinary(const Instruction& inst, const Value& a, const Value& b);
    Value AddExtInst(Frame& frame, const Instruction& inst);

    uint32_t GetScalarCount(uint32_t type_id);
    bool Is32Bit(uint32_t type_id) const;
    uint32_t GetTypeOf(const Frame& frame, uint32_t id) const;
    // CLAUDE_COMMENT For literal indexes, updates |type_id| and returns the index of the first scalar
    uint32_t GetScalarIndex(uint32_t& type_id, const Instruction& inst, uint32_t first_index_word);

    Value UnknownValue(uint32_t type_id);
    Value GetValue(const Frame& frame, uint32_t id);
    void AddConstant(uint32_t id, Value& value);
    Operand GetIndex(const Frame& frame, uint32_t id);

    Pointer GetPointer(const Frame& frame, uint32_t id);
    Pointer GetVariablePointer(const Variable& variable);
    void Offset(Pointer& pointer, Operand index, uint32_t stride);
    Value Load(const Pointer& pointer, uint32_t type_id);
    void LoadMemory(const Pointer& pointer, uint32_t type_id, Value& value);
    void Store(const Pointer& pointer, const Value& value);
    void Check(const Pointer& pointer, uint32_t type_id, const Instruction& inst);

    const MemberLayout& GetMemberLayout(uint32_t struct_id, uint32_t member);
    uint32_t GetArrayStride(uint32_t type_id);

    BufferAccessProgramBuilder builder_;
    uint32_t glsl_std_450_id_ = 0;

    // CLAUDE_COMMENT Shared by all functions
    vvl::unordered_map<uint32_t, Pointer> variables_;
    vvl::unordered_map<uint32_t, uint32_t> scalar_counts_;
    vvl::unordered_map<uint32_t, uint32_t> array_strides_;
    vvl::unordered_map<uint64_t, MemberLayout> member_layouts_;
    vvl::unordered_map<uint32_t, uint32_t> byte_sizes_;
};

}  // namespace spirv
}  // namespace gpuav
