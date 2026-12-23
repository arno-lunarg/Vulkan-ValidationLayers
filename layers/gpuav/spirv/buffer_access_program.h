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

#include <vulkan/vulkan_core.h>
#include <array>
#include <cstdint>
#include <map>
#include <vector>

namespace gpuav {
namespace spirv {

// CLAUDE_COMMENT What is left of a shader once reduced to its UBO/SSBO accesses, see buffer_access.h for the encoding
struct BufferAccessProgram {
    std::vector<std::array<uint32_t, 4>> code;

    uint32_t shader_id = 0;
    VkShaderStageFlagBits stage = VK_SHADER_STAGE_ALL;
    std::array<uint32_t, 3> local_size = {1, 1, 1};

    // CLAUDE_COMMENT Accesses are not the same for all invocations. Example: data[gl_VertexIndex]
    bool per_invocation = false;
    bool uses_push_constants = false;
    bool uses_dynamic_offsets = false;
};

// CLAUDE_COMMENT
// Builds a BufferAccessProgram.
// Input is a control flow graph of simple instructions. Registers are not SSA: a "slot" can be written many times, it is how
// variables and OpPhi are represented.
//
// Values that can't be computed outside of the shader are "unknown" (Example: result of a texture fetch).
// Finish() removes every check depending on an unknown value, then everything not needed by the remaining checks.
class BufferAccessProgramBuilder {
  public:
    struct Operand {
        uint32_t value = 0;
        bool is_register = false;

        bool operator==(const Operand& other) const { return value == other.value && is_register == other.is_register; }
        bool operator<(const Operand& other) const {
            return is_register != other.is_register ? is_register < other.is_register : value < other.value;
        }
    };
    static Operand Immediate(uint32_t value) { return {value, false}; }
    static Operand Register(uint32_t index) { return {index, true}; }
    static Operand Unknown() { return Register(kUnknownRegister); }
    static bool IsUnknown(const Operand& operand) { return operand.is_register && operand.value == kUnknownRegister; }

    // CLAUDE_COMMENT A UBO/SSBO binding
    struct Buffer {
        uint32_t set = 0;
        uint32_t binding = 0;
        uint32_t start = 0;
        uint32_t count = 0;
        bool variable_count = false;
        bool dynamic = false;
        uint32_t dynamic_start = 0;
        // CLAUDE_COMMENT Atomics are visible to other invocations, can't tell which value will be loaded
        bool has_atomics = false;
    };
    uint32_t GetBuffer(const Buffer& buffer);
    void MarkAtomic(uint32_t buffer) { buffers_[buffer].has_atomics = true; }

    // CLAUDE_COMMENT Returns the first of |count| consecutive slots
    uint32_t NewSlots(uint32_t count);

    // CLAUDE_COMMENT Instructions are added to the current block, a block can only be made current once
    uint32_t NewBlock();
    void SetCurrentBlock(uint32_t block);
    uint32_t CurrentBlock() const { return current_block_; }

    Operand Emit(uint32_t opcode, Operand a, Operand b = {}, Operand c = {});
    Operand LoadBuffer(uint32_t buffer, Operand desc_index, Operand offset, uint32_t constant_offset);
    Operand BufferSize(uint32_t buffer, Operand desc_index);
    void Check(uint32_t buffer, Operand desc_index, Operand offset, uint32_t constant_offset, uint32_t inst_position);
    // CLAUDE_COMMENT The shader writes to the buffer, what is loaded after can't be known
    void StoreBuffer(uint32_t buffer);

    Operand LoadSlot(uint32_t slot);
    void StoreSlot(uint32_t slot, Operand value);
    // CLAUDE_COMMENT |count| slots from |first_slot| are used as an array
    Operand LoadSlotIndexed(uint32_t first_slot, uint32_t count, Operand index);
    void StoreSlotIndexed(uint32_t first_slot, uint32_t count, Operand index, Operand value);
    // CLAUDE_COMMENT Used for OpPhi: write a slot at the end of a block that is already complete
    void StoreSlotAtBlockEnd(uint32_t block, uint32_t slot, Operand value);

    // CLAUDE_COMMENT Block terminators
    void Jump(uint32_t block);
    void Branch(Operand condition, uint32_t true_block, uint32_t false_block);
    void End();

    // CLAUDE_COMMENT To give up on shaders so large that analyzing them would be too slow
    bool IsTooLarge() const { return instruction_count_ > kMaxInstructions || is_slot_.size() > kMaxInstructions; }

    // CLAUDE_COMMENT Returns false if shader is too complex
    // out_program.code is empty if there is nothing to check
    [[nodiscard]] bool Finish(BufferAccessProgram& out_program);

  private:
    static constexpr uint32_t kUnknownRegister = 0;
    static constexpr uint32_t kMaxInstructions = 1u << 18;
    static constexpr uint32_t kNoRegister = ~0u;

    struct Instruction {
        uint32_t opcode = 0;
        uint32_t dst = kNoRegister;
        Operand src[3];
        uint32_t buffer = 0;
        uint32_t constant_offset = 0;
        uint32_t inst_position = 0;
        // CLAUDE_COMMENT Slot array, for LoadIndexed/StoreIndexed
        uint32_t array_first = 0;
        uint32_t array_count = 0;
        bool is_unknown = false;
    };

    struct Block {
        std::vector<Instruction> instructions;
        // CLAUDE_COMMENT No successors: end of the program. Two: branch on condition
        std::vector<uint32_t> successors;
        Operand condition;
    };

    // CLAUDE_COMMENT Control flow information, block with index |blocks_.size()| is the end of the program
    struct ControlFlow {
        std::vector<uint32_t> order;  // CLAUDE_COMMENT reachable blocks, in reverse post order
        std::vector<bool> reachable;
        std::vector<uint32_t> post_dominators;
        // CLAUDE_COMMENT For each block, the blocks ending with a branch deciding if it is executed
        std::vector<std::vector<uint32_t>> controlled_by;
    };
    ControlFlow AnalyzeControlFlow() const;

    template <typename Func>
    static void ForEachRead(const Instruction& inst, Func&& func);
    template <typename Func>
    static void ForEachWrite(const Instruction& inst, Func&& func);

    void FindOverwrittenLoads(const ControlFlow& cf);
    void RemoveUnknown(const ControlFlow& cf);
    void RemoveUnused(const ControlFlow& cf);
    void SkipBranch(uint32_t block, const ControlFlow& cf);
    [[nodiscard]] bool AllocateRegisters(const ControlFlow& cf);
    void Encode(const ControlFlow& cf, BufferAccessProgram& out_program) const;

    std::vector<Buffer> buffers_;
    std::vector<Block> blocks_;
    uint32_t current_block_ = 0;
    uint32_t instruction_count_ = 0;
    // CLAUDE_COMMENT For each register, register 0 is kUnknownRegister
    std::vector<bool> is_slot_ = {false};

    // CLAUDE_COMMENT Following are only valid inside current block, to not compute/load/check the same thing twice
    using ValueKey = std::array<uint32_t, 9>;
    std::map<ValueKey, Operand> block_values_;
    std::map<uint32_t, Operand> block_slots_;

    uint32_t NewRegister();
    Instruction& AddInstruction(const Instruction& inst);
    Operand AddValue(Instruction inst);
    void ForgetValues(uint32_t opcode);
};

}  // namespace spirv
}  // namespace gpuav
