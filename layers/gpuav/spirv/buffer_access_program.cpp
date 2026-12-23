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

#include "buffer_access_program.h"

#include <algorithm>
#include <cassert>
#include <set>
#include <utility>

#include "gpuav/shaders/validation_cmd/buffer_access.h"

namespace gpuav {
namespace spirv {

// CLAUDE_COMMENT Only used while building, never makes it to the GPU
static constexpr uint32_t kOpBufferStore = 0xFF;

uint32_t BufferAccessProgramBuilder::GetBuffer(const Buffer& buffer) {
    for (uint32_t i = 0; i < buffers_.size(); ++i) {
        if (buffers_[i].set == buffer.set && buffers_[i].binding == buffer.binding) {
            return i;
        }
    }
    buffers_.emplace_back(buffer);
    return uint32_t(buffers_.size() - 1);
}

uint32_t BufferAccessProgramBuilder::NewSlots(uint32_t count) {
    const uint32_t first_slot = uint32_t(is_slot_.size());
    is_slot_.insert(is_slot_.end(), count, true);
    return first_slot;
}

uint32_t BufferAccessProgramBuilder::NewRegister() {
    is_slot_.emplace_back(false);
    return uint32_t(is_slot_.size() - 1);
}

uint32_t BufferAccessProgramBuilder::NewBlock() {
    blocks_.emplace_back();
    return uint32_t(blocks_.size() - 1);
}

void BufferAccessProgramBuilder::SetCurrentBlock(uint32_t block) {
    current_block_ = block;
    block_values_.clear();
    block_slots_.clear();
}

BufferAccessProgramBuilder::Instruction& BufferAccessProgramBuilder::AddInstruction(const Instruction& inst) {
    instruction_count_++;
    return blocks_[current_block_].instructions.emplace_back(inst);
}

BufferAccessProgramBuilder::Operand BufferAccessProgramBuilder::AddValue(Instruction inst) {
    for (const Operand& src : inst.src) {
        if (IsUnknown(src)) {
            return Unknown();
        }
    }

    const uint32_t register_mask =
        uint32_t(inst.src[0].is_register) | uint32_t(inst.src[1].is_register) << 1 | uint32_t(inst.src[2].is_register) << 2;
    const ValueKey key = {inst.opcode, register_mask,        inst.src[0].value, inst.src[1].value, inst.src[2].value,
                          inst.buffer, inst.constant_offset, inst.array_first,  inst.array_count};
    auto [it, inserted] = block_values_.try_emplace(key);
    if (inserted) {
        inst.dst = NewRegister();
        it->second = Register(inst.dst);
        AddInstruction(inst);
    }
    return it->second;
}

void BufferAccessProgramBuilder::ForgetValues(uint32_t opcode) {
    // CLAUDE_COMMENT Opcode is the first element of the keys
    block_values_.erase(block_values_.lower_bound(ValueKey{opcode}), block_values_.lower_bound(ValueKey{opcode + 1}));
}

// CLAUDE_COMMENT Most of offsets computations only involve constants
static bool ConstantFold(uint32_t opcode, uint32_t a, uint32_t b, uint32_t c, uint32_t& out_value) {
    using namespace shader;
    switch (opcode) {
        case kBufferAccessOp_IAdd:
            out_value = a + b;
            return true;
        case kBufferAccessOp_ISub:
            out_value = a - b;
            return true;
        case kBufferAccessOp_IMul:
            out_value = a * b;
            return true;
        case kBufferAccessOp_And:
            out_value = a & b;
            return true;
        case kBufferAccessOp_Or:
            out_value = a | b;
            return true;
        case kBufferAccessOp_ShiftLeft:
            out_value = b < 32 ? a << b : 0;
            return true;
        case kBufferAccessOp_ShiftRight:
            out_value = b < 32 ? a >> b : 0;
            return true;
        case kBufferAccessOp_IEqual:
            out_value = a == b;
            return true;
        case kBufferAccessOp_INotEqual:
            out_value = a != b;
            return true;
        case kBufferAccessOp_ULess:
            out_value = a < b;
            return true;
        case kBufferAccessOp_Select:
            out_value = a != 0 ? b : c;
            return true;
        default:
            return false;
    }
}

BufferAccessProgramBuilder::Operand BufferAccessProgramBuilder::Emit(uint32_t opcode, Operand a, Operand b, Operand c) {
    using namespace shader;
    if (!a.is_register && !b.is_register && !c.is_register) {
        uint32_t value = 0;
        if (ConstantFold(opcode, a.value, b.value, c.value, value)) {
            return Immediate(value);
        }
    }

    if (opcode == kBufferAccessOp_IAdd || opcode == kBufferAccessOp_IMul) {
        // CLAUDE_COMMENT Both are commutative
        if (!a.is_register) {
            std::swap(a, b);
        }
        const uint32_t identity = opcode == kBufferAccessOp_IAdd ? 0 : 1;
        if (b == Immediate(identity)) {
            return a;
        }
    }

    Instruction inst;
    inst.opcode = opcode;
    inst.src[0] = a;
    inst.src[1] = b;
    inst.src[2] = c;
    return AddValue(inst);
}

BufferAccessProgramBuilder::Operand BufferAccessProgramBuilder::LoadBuffer(uint32_t buffer, Operand desc_index, Operand offset,
                                                                           uint32_t constant_offset) {
    Instruction inst;
    inst.opcode = shader::kBufferAccessOp_LoadBuffer;
    inst.src[0] = desc_index;
    inst.src[1] = offset;
    inst.buffer = buffer;
    inst.constant_offset = constant_offset;
    return AddValue(inst);
}

BufferAccessProgramBuilder::Operand BufferAccessProgramBuilder::BufferSize(uint32_t buffer, Operand desc_index) {
    Instruction inst;
    inst.opcode = shader::kBufferAccessOp_BufferSize;
    inst.src[0] = desc_index;
    inst.buffer = buffer;
    return AddValue(inst);
}

void BufferAccessProgramBuilder::Check(uint32_t buffer, Operand desc_index, Operand offset, uint32_t constant_offset,
                                       uint32_t inst_position) {
    if (IsUnknown(desc_index) || IsUnknown(offset)) {
        return;
    }

    // CLAUDE_COMMENT Only keep the check with the highest constant offset. Example, only c has to be checked:
    //   a = data[i].x;
    //   b = data[i].y;
    //   c = data[i].z;
    for (Instruction& inst : blocks_[current_block_].instructions) {
        if (inst.opcode == shader::kBufferAccessOp_Check && inst.buffer == buffer && inst.src[0] == desc_index &&
            inst.src[1] == offset) {
            if (constant_offset > inst.constant_offset) {
                inst.constant_offset = constant_offset;
                inst.inst_position = inst_position;
            }
            return;
        }
    }

    Instruction inst;
    inst.opcode = shader::kBufferAccessOp_Check;
    inst.src[0] = desc_index;
    inst.src[1] = offset;
    inst.buffer = buffer;
    inst.constant_offset = constant_offset;
    inst.inst_position = inst_position;
    AddInstruction(inst);
}

void BufferAccessProgramBuilder::StoreBuffer(uint32_t buffer) {
    Instruction inst;
    inst.opcode = kOpBufferStore;
    inst.buffer = buffer;
    AddInstruction(inst);

    // CLAUDE_COMMENT Next loads can't reuse values loaded before the store
    ForgetValues(shader::kBufferAccessOp_LoadBuffer);
}

BufferAccessProgramBuilder::Operand BufferAccessProgramBuilder::LoadSlot(uint32_t slot) {
    auto [it, inserted] = block_slots_.try_emplace(slot);
    if (inserted) {
        // CLAUDE_COMMENT The slot can be overwritten while the loaded value is still used, so it has to be copied
        Instruction inst;
        inst.opcode = shader::kBufferAccessOp_Mov;
        inst.dst = NewRegister();
        inst.src[0] = Register(slot);
        AddInstruction(inst);
        it->second = Register(inst.dst);
    }
    return it->second;
}

void BufferAccessProgramBuilder::StoreSlot(uint32_t slot, Operand value) {
    StoreSlotAtBlockEnd(current_block_, slot, value);
    block_slots_[slot] = value;
    // CLAUDE_COMMENT Values loaded with LoadSlotIndexed() could come from this slot
    ForgetValues(shader::kBufferAccessOp_LoadIndexed);
}

void BufferAccessProgramBuilder::StoreSlotAtBlockEnd(uint32_t block, uint32_t slot, Operand value) {
    Instruction inst;
    inst.opcode = shader::kBufferAccessOp_Mov;
    inst.dst = slot;
    inst.src[0] = value;
    instruction_count_++;
    blocks_[block].instructions.emplace_back(inst);
}

BufferAccessProgramBuilder::Operand BufferAccessProgramBuilder::LoadSlotIndexed(uint32_t first_slot, uint32_t count,
                                                                                Operand index) {
    if (!index.is_register) {
        return index.value < count ? LoadSlot(first_slot + index.value) : Unknown();
    }
    Instruction inst;
    inst.opcode = shader::kBufferAccessOp_LoadIndexed;
    inst.src[0] = index;
    inst.array_first = first_slot;
    inst.array_count = count;
    return AddValue(inst);
}

void BufferAccessProgramBuilder::StoreSlotIndexed(uint32_t first_slot, uint32_t count, Operand index, Operand value) {
    if (!index.is_register) {
        if (index.value < count) {
            StoreSlot(first_slot + index.value, value);
        }
        return;
    }
    Instruction inst;
    inst.opcode = shader::kBufferAccessOp_StoreIndexed;
    inst.src[0] = index;
    inst.src[1] = value;
    inst.array_first = first_slot;
    inst.array_count = count;
    AddInstruction(inst);

    ForgetValues(shader::kBufferAccessOp_LoadIndexed);
    block_slots_.clear();
}

void BufferAccessProgramBuilder::Jump(uint32_t block) { blocks_[current_block_].successors = {block}; }

void BufferAccessProgramBuilder::Branch(Operand condition, uint32_t true_block, uint32_t false_block) {
    if (true_block == false_block) {
        Jump(true_block);
    } else if (!condition.is_register) {
        Jump(condition.value != 0 ? true_block : false_block);
    } else {
        blocks_[current_block_].condition = condition;
        blocks_[current_block_].successors = {true_block, false_block};
    }
}

void BufferAccessProgramBuilder::End() { blocks_[current_block_].successors.clear(); }

template <typename Func>
void BufferAccessProgramBuilder::ForEachRead(const Instruction& inst, Func&& func) {
    for (const Operand& src : inst.src) {
        if (src.is_register) {
            func(src.value);
        }
    }
    if (inst.opcode == shader::kBufferAccessOp_LoadIndexed) {
        for (uint32_t i = 0; i < inst.array_count; ++i) {
            func(inst.array_first + i);
        }
    }
}

template <typename Func>
void BufferAccessProgramBuilder::ForEachWrite(const Instruction& inst, Func&& func) {
    if (inst.opcode == shader::kBufferAccessOp_StoreIndexed) {
        for (uint32_t i = 0; i < inst.array_count; ++i) {
            func(inst.array_first + i);
        }
    } else if (inst.dst != kNoRegister) {
        func(inst.dst);
    }
}

// CLAUDE_COMMENT Post order traversal, without recursion as shaders can have thousands of blocks
template <typename GetSuccessors>
static std::vector<uint32_t> PostOrder(uint32_t first, uint32_t count, GetSuccessors&& get_successors) {
    std::vector<uint32_t> order;
    std::vector<bool> visited(count, false);
    std::vector<std::pair<uint32_t, uint32_t>> stack = {{first, 0}};
    visited[first] = true;
    while (!stack.empty()) {
        auto& [node, successor_i] = stack.back();
        const std::vector<uint32_t>& successors = get_successors(node);
        if (successor_i == successors.size()) {
            order.emplace_back(node);
            stack.pop_back();
            continue;
        }
        const uint32_t successor = successors[successor_i++];
        if (!visited[successor]) {
            visited[successor] = true;
            stack.emplace_back(successor, 0);
        }
    }
    return order;
}

BufferAccessProgramBuilder::ControlFlow BufferAccessProgramBuilder::AnalyzeControlFlow() const {
    const uint32_t block_count = uint32_t(blocks_.size());
    const uint32_t program_end = block_count;

    ControlFlow cf;
    cf.order = PostOrder(0, block_count, [this](uint32_t b) -> const std::vector<uint32_t>& { return blocks_[b].successors; });
    std::reverse(cf.order.begin(), cf.order.end());

    cf.reachable.resize(block_count, false);
    std::vector<std::vector<uint32_t>> predecessors(block_count + 1);
    for (const uint32_t b : cf.order) {
        cf.reachable[b] = true;
        for (const uint32_t successor : blocks_[b].successors) {
            predecessors[successor].emplace_back(b);
        }
        if (blocks_[b].successors.empty()) {
            predecessors[program_end].emplace_back(b);
        }
    }

    // CLAUDE_COMMENT Post dominators: "A Simple, Fast Dominance Algorithm" (Cooper, Harvey, Kennedy), on the reversed graph
    std::vector<uint32_t> post_order = PostOrder(
        program_end, block_count + 1, [&predecessors](uint32_t b) -> const std::vector<uint32_t>& { return predecessors[b]; });
    std::vector<uint32_t> post_order_index(block_count + 1, 0);
    for (uint32_t i = 0; i < post_order.size(); ++i) {
        post_order_index[post_order[i]] = i;
    }

    constexpr uint32_t kNone = ~0u;
    cf.post_dominators.resize(block_count + 1, kNone);
    cf.post_dominators[program_end] = program_end;
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
            const uint32_t b = *it;
            if (b == program_end) {
                continue;
            }
            uint32_t new_post_dominator = blocks_[b].successors.empty() ? program_end : kNone;
            for (const uint32_t successor : blocks_[b].successors) {
                if (cf.post_dominators[successor] == kNone) {
                    continue;
                }
                if (new_post_dominator == kNone) {
                    new_post_dominator = successor;
                    continue;
                }
                uint32_t other = successor;
                while (new_post_dominator != other) {
                    while (post_order_index[new_post_dominator] < post_order_index[other]) {
                        new_post_dominator = cf.post_dominators[new_post_dominator];
                    }
                    while (post_order_index[other] < post_order_index[new_post_dominator]) {
                        other = cf.post_dominators[other];
                    }
                }
            }
            if (new_post_dominator != cf.post_dominators[b]) {
                cf.post_dominators[b] = new_post_dominator;
                changed = true;
            }
        }
    }
    // CLAUDE_COMMENT Blocks inside infinite loops
    std::replace(cf.post_dominators.begin(), cf.post_dominators.end(), kNone, program_end);

    cf.controlled_by.resize(block_count);
    for (const uint32_t b : cf.order) {
        if (blocks_[b].successors.size() != 2) {
            continue;
        }
        for (uint32_t controlled : blocks_[b].successors) {
            while (controlled != cf.post_dominators[b] && controlled != program_end) {
                cf.controlled_by[controlled].emplace_back(b);
                controlled = cf.post_dominators[controlled];
            }
        }
    }

    return cf;
}

// CLAUDE_COMMENT Example, the index can only be computed for the first access:
//   data[index] = 0;  // index and data[] are in the same buffer
//   data[index] = 1;
void BufferAccessProgramBuilder::FindOverwrittenLoads(const ControlFlow& cf) {
    for (uint32_t buffer_i = 0; buffer_i < buffers_.size(); ++buffer_i) {
        // CLAUDE_COMMENT Was the buffer written when entering the block
        std::vector<bool> written(blocks_.size(), buffers_[buffer_i].has_atomics);
        bool changed = true;
        while (changed) {
            changed = false;
            for (const uint32_t b : cf.order) {
                bool is_written = written[b];
                for (Instruction& inst : blocks_[b].instructions) {
                    if (inst.buffer != buffer_i) {
                        continue;
                    }
                    if (inst.opcode == kOpBufferStore) {
                        is_written = true;
                    } else if (inst.opcode == shader::kBufferAccessOp_LoadBuffer) {
                        inst.is_unknown |= is_written;
                    }
                }
                for (const uint32_t successor : blocks_[b].successors) {
                    if (is_written && !written[successor]) {
                        written[successor] = true;
                        changed = true;
                    }
                }
            }
        }
    }
}

// CLAUDE_COMMENT The branch is not taken, go to where both sides meet
void BufferAccessProgramBuilder::SkipBranch(uint32_t block, const ControlFlow& cf) {
    const uint32_t post_dominator = cf.post_dominators[block];
    blocks_[block].condition = {};
    if (post_dominator == blocks_.size()) {
        blocks_[block].successors.clear();
    } else {
        blocks_[block].successors = {post_dominator};
    }
}

void BufferAccessProgramBuilder::RemoveUnknown(const ControlFlow& cf) {
    std::vector<bool> unknown_registers(is_slot_.size(), false);
    unknown_registers[kUnknownRegister] = true;
    // CLAUDE_COMMENT Blocks for which it is unknown if (or how many times) they are executed
    std::vector<bool> unknown_blocks(blocks_.size(), false);

    auto reads_unknown = [&unknown_registers](const Instruction& inst) {
        bool is_unknown = inst.is_unknown;
        ForEachRead(inst, [&](uint32_t reg) { is_unknown |= unknown_registers[reg]; });
        return is_unknown;
    };
    auto is_branch_unknown = [&](uint32_t b) {
        return blocks_[b].condition.is_register && unknown_registers[blocks_[b].condition.value];
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (const uint32_t b : cf.order) {
            if (!unknown_blocks[b]) {
                for (const uint32_t branch : cf.controlled_by[b]) {
                    if (unknown_blocks[branch] || is_branch_unknown(branch)) {
                        unknown_blocks[b] = true;
                        changed = true;
                        break;
                    }
                }
            }
            for (const Instruction& inst : blocks_[b].instructions) {
                const bool is_unknown = reads_unknown(inst);
                ForEachWrite(inst, [&](uint32_t reg) {
                    if (!unknown_registers[reg] && (is_unknown || (is_slot_[reg] && unknown_blocks[b]))) {
                        unknown_registers[reg] = true;
                        changed = true;
                    }
                });
            }
        }
    }

    for (const uint32_t b : cf.order) {
        std::vector<Instruction>& instructions = blocks_[b].instructions;
        instructions.erase(std::remove_if(instructions.begin(), instructions.end(),
                                          [&](const Instruction& inst) {
                                              return inst.opcode == shader::kBufferAccessOp_Check && reads_unknown(inst);
                                          }),
                           instructions.end());
        if (is_branch_unknown(b)) {
            SkipBranch(b, cf);
        }
    }
}

// CLAUDE_COMMENT Only keep what is needed by the checks: values they use, branches leading to them, values used by those
// branches...
void BufferAccessProgramBuilder::RemoveUnused(const ControlFlow& cf) {
    struct Location {
        uint32_t block;
        uint32_t instruction;
    };
    std::vector<std::vector<Location>> writes(is_slot_.size());
    std::vector<std::vector<bool>> used_instructions(blocks_.size());
    std::vector<Location> to_visit;

    for (const uint32_t b : cf.order) {
        const std::vector<Instruction>& instructions = blocks_[b].instructions;
        used_instructions[b].resize(instructions.size(), false);
        for (uint32_t i = 0; i < instructions.size(); ++i) {
            ForEachWrite(instructions[i], [&](uint32_t reg) { writes[reg].emplace_back(Location{b, i}); });
            if (instructions[i].opcode == shader::kBufferAccessOp_Check) {
                used_instructions[b][i] = true;
                to_visit.emplace_back(Location{b, i});
            }
        }
    }

    std::vector<bool> used_registers(is_slot_.size(), false);
    auto use_register = [&](uint32_t reg) {
        if (used_registers[reg]) {
            return;
        }
        used_registers[reg] = true;
        for (const Location& write : writes[reg]) {
            if (!used_instructions[write.block][write.instruction]) {
                used_instructions[write.block][write.instruction] = true;
                to_visit.emplace_back(write);
            }
        }
    };

    std::vector<bool> used_blocks(blocks_.size(), false);
    std::vector<bool> used_branches(blocks_.size(), false);
    while (!to_visit.empty()) {
        const Location location = to_visit.back();
        to_visit.pop_back();
        ForEachRead(blocks_[location.block].instructions[location.instruction], use_register);

        std::vector<uint32_t> blocks_to_visit = {location.block};
        while (!blocks_to_visit.empty()) {
            const uint32_t b = blocks_to_visit.back();
            blocks_to_visit.pop_back();
            if (used_blocks[b]) {
                continue;
            }
            used_blocks[b] = true;
            for (const uint32_t branch : cf.controlled_by[b]) {
                used_branches[branch] = true;
                use_register(blocks_[branch].condition.value);
                blocks_to_visit.emplace_back(branch);
            }
        }
    }

    for (const uint32_t b : cf.order) {
        std::vector<Instruction>& instructions = blocks_[b].instructions;
        uint32_t kept_count = 0;
        for (uint32_t i = 0; i < instructions.size(); ++i) {
            if (used_instructions[b][i]) {
                instructions[kept_count++] = instructions[i];
            }
        }
        instructions.resize(kept_count);

        if (blocks_[b].successors.size() == 2 && !used_branches[b]) {
            SkipBranch(b, cf);
        }
    }

    // CLAUDE_COMMENT Skip blocks left with nothing to do
    for (const uint32_t b : cf.order) {
        for (uint32_t& successor : blocks_[b].successors) {
            // CLAUDE_COMMENT Limit is for empty infinite loops
            for (uint32_t i = 0; i < blocks_.size(); ++i) {
                const Block& block = blocks_[successor];
                if (!block.instructions.empty() || block.successors.size() != 1) {
                    break;
                }
                successor = block.successors[0];
            }
        }
    }
}

// CLAUDE_COMMENT Linear scan
bool BufferAccessProgramBuilder::AllocateRegisters(const ControlFlow& cf) {
    constexpr uint32_t kNotAllocated = ~0u;
    std::vector<uint32_t> allocations(is_slot_.size(), kNotAllocated);

    // CLAUDE_COMMENT Arrays need consecutive registers, for simplicity they are allocated for the whole program
    uint32_t array_registers_count = 0;
    for (const uint32_t b : cf.order) {
        for (const Instruction& inst : blocks_[b].instructions) {
            if (inst.array_count == 0 || allocations[inst.array_first] != kNotAllocated) {
                continue;
            }
            for (uint32_t i = 0; i < inst.array_count; ++i) {
                allocations[inst.array_first + i] = array_registers_count++;
            }
        }
    }
    if (array_registers_count >= shader::kBufferAccess_MaxRegisters) {
        return false;
    }

    // CLAUDE_COMMENT Give an index to all registers left
    std::vector<uint32_t> indices(is_slot_.size(), kNotAllocated);
    std::vector<uint32_t> registers;
    auto add_register = [&](uint32_t reg) {
        if (allocations[reg] == kNotAllocated && indices[reg] == kNotAllocated) {
            indices[reg] = uint32_t(registers.size());
            registers.emplace_back(reg);
        }
    };
    for (const uint32_t b : cf.order) {
        for (const Instruction& inst : blocks_[b].instructions) {
            ForEachRead(inst, add_register);
            ForEachWrite(inst, add_register);
        }
        if (blocks_[b].condition.is_register) {
            add_register(blocks_[b].condition.value);
        }
    }

    // CLAUDE_COMMENT Find which registers are used by next blocks
    const size_t set_size = (registers.size() + 63) / 64;
    using RegisterSet = std::vector<uint64_t>;
    if (set_size * cf.order.size() > kMaxInstructions * 8) {
        return false;
    }
    std::vector<RegisterSet> reads(blocks_.size());  // CLAUDE_COMMENT before any write in the block
    std::vector<RegisterSet> writes(blocks_.size());
    std::vector<RegisterSet> live_in(blocks_.size());
    std::vector<RegisterSet> live_out(blocks_.size());
    for (const uint32_t b : cf.order) {
        reads[b].resize(set_size, 0);
        writes[b].resize(set_size, 0);
        live_in[b].resize(set_size, 0);
        live_out[b].resize(set_size, 0);
        auto add_read = [&](uint32_t reg) {
            const uint32_t index = indices[reg];
            if (index != kNotAllocated && !(writes[b][index / 64] >> (index % 64) & 1)) {
                reads[b][index / 64] |= uint64_t(1) << (index % 64);
            }
        };
        for (const Instruction& inst : blocks_[b].instructions) {
            ForEachRead(inst, add_read);
            ForEachWrite(inst, [&](uint32_t reg) {
                const uint32_t index = indices[reg];
                if (index != kNotAllocated) {
                    writes[b][index / 64] |= uint64_t(1) << (index % 64);
                }
            });
        }
        if (blocks_[b].condition.is_register) {
            add_read(blocks_[b].condition.value);
        }
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = cf.order.rbegin(); it != cf.order.rend(); ++it) {
            const uint32_t b = *it;
            for (size_t i = 0; i < set_size; ++i) {
                for (const uint32_t successor : blocks_[b].successors) {
                    live_out[b][i] |= live_in[successor][i];
                }
                const uint64_t new_live_in = reads[b][i] | (live_out[b][i] & ~writes[b][i]);
                changed |= new_live_in != live_in[b][i];
                live_in[b][i] = new_live_in;
            }
        }
    }

    // CLAUDE_COMMENT [first, last] position each register is used
    struct Interval {
        uint32_t index;
        uint32_t first = ~0u;
        uint32_t last = 0;
    };
    std::vector<Interval> intervals(registers.size());
    for (uint32_t i = 0; i < intervals.size(); ++i) {
        intervals[i].index = i;
    }
    uint32_t position = 0;
    auto extend = [&](uint32_t reg) {
        if (indices[reg] != kNotAllocated) {
            Interval& interval = intervals[indices[reg]];
            interval.first = std::min(interval.first, position);
            interval.last = std::max(interval.last, position);
        }
    };
    auto extend_set = [&](const RegisterSet& set) {
        for (uint32_t i = 0; i < registers.size(); ++i) {
            if (set[i / 64] >> (i % 64) & 1) {
                extend(registers[i]);
            }
        }
    };
    for (const uint32_t b : cf.order) {
        extend_set(live_in[b]);
        position++;
        for (const Instruction& inst : blocks_[b].instructions) {
            ForEachRead(inst, extend);
            ForEachWrite(inst, extend);
            position++;
        }
        if (blocks_[b].condition.is_register) {
            extend(blocks_[b].condition.value);
        }
        extend_set(live_out[b]);
        position++;
    }

    std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) { return a.first < b.first; });
    std::set<uint32_t> available;
    for (uint32_t i = array_registers_count; i < shader::kBufferAccess_MaxRegisters; ++i) {
        available.insert(i);
    }
    std::multimap<uint32_t, uint32_t> active;  // CLAUDE_COMMENT last position => allocated register
    for (const Interval& interval : intervals) {
        // CLAUDE_COMMENT An instruction can write to a register it reads
        while (!active.empty() && active.begin()->first <= interval.first) {
            available.insert(active.begin()->second);
            active.erase(active.begin());
        }
        if (available.empty()) {
            return false;
        }
        allocations[registers[interval.index]] = *available.begin();
        active.emplace(interval.last, *available.begin());
        available.erase(available.begin());
    }

    for (const uint32_t b : cf.order) {
        for (Instruction& inst : blocks_[b].instructions) {
            for (Operand& src : inst.src) {
                if (src.is_register) {
                    src.value = allocations[src.value];
                }
            }
            if (inst.dst != kNoRegister) {
                inst.dst = allocations[inst.dst];
            }
            if (inst.array_count != 0) {
                inst.array_first = allocations[inst.array_first];
            }
        }
        if (blocks_[b].condition.is_register) {
            blocks_[b].condition.value = allocations[blocks_[b].condition.value];
        }
    }
    return true;
}

void BufferAccessProgramBuilder::Encode(const ControlFlow& cf, BufferAccessProgram& out_program) const {
    using namespace shader;

    auto add = [&out_program](uint32_t opcode, uint32_t dst, const Operand& a, const Operand& b, const Operand& c) {
        const uint32_t immediate_mask = uint32_t(!a.is_register) | uint32_t(!b.is_register) << 1 | uint32_t(!c.is_register) << 2;
        out_program.code.emplace_back(
            std::array<uint32_t, 4>{opcode | (immediate_mask << kBufferAccess_ImmediateShift) | (dst << kBufferAccess_DstShift),
                                    a.value, b.value, c.value});
    };

    std::vector<uint32_t> block_positions(blocks_.size(), 0);
    std::vector<std::pair<uint32_t, uint32_t>> targets_to_patch;  // CLAUDE_COMMENT {instruction, index of the block in the uvec4}
    for (uint32_t order_i = 0; order_i < cf.order.size(); ++order_i) {
        const Block& block = blocks_[cf.order[order_i]];
        block_positions[cf.order[order_i]] = uint32_t(out_program.code.size());

        for (const Instruction& inst : block.instructions) {
            const uint32_t dst = inst.dst != kNoRegister ? inst.dst : 0;
            switch (inst.opcode) {
                case kBufferAccessOp_LoadIndexed:
                    add(inst.opcode, dst, inst.src[0], Immediate(inst.array_first), Immediate(inst.array_count));
                    break;
                case kBufferAccessOp_StoreIndexed:
                    add(inst.opcode, inst.array_first, inst.src[0], inst.src[1], Immediate(inst.array_count));
                    break;
                case kBufferAccessOp_LoadBuffer:
                case kBufferAccessOp_BufferSize:
                case kBufferAccessOp_Check: {
                    add(inst.opcode, dst, inst.src[0], inst.src[1], Immediate(inst.constant_offset));
                    const Buffer& buffer = buffers_[inst.buffer];
                    uint32_t set_and_flags = buffer.set;
                    set_and_flags |= buffer.variable_count ? kBufferAccess_FlagVariableCount : 0;
                    if (buffer.dynamic && inst.opcode == kBufferAccessOp_LoadBuffer) {
                        set_and_flags |= kBufferAccess_FlagDynamicOffset;
                        out_program.uses_dynamic_offsets = true;
                    }
                    const uint32_t extra = inst.opcode == kBufferAccessOp_Check ? inst.inst_position : buffer.dynamic_start;
                    out_program.code.emplace_back(std::array<uint32_t, 4>{set_and_flags, buffer.start, buffer.count, extra});
                } break;
                case kBufferAccessOp_LoadBuiltIn:
                    out_program.per_invocation |= inst.src[0].value < kBufferAccessBuiltIn_NumWorkgroups;
                    add(inst.opcode, dst, inst.src[0], inst.src[1], inst.src[2]);
                    break;
                case kBufferAccessOp_LoadPushConstant:
                    out_program.uses_push_constants = true;
                    add(inst.opcode, dst, inst.src[0], inst.src[1], inst.src[2]);
                    break;
                default:
                    add(inst.opcode, dst, inst.src[0], inst.src[1], inst.src[2]);
                    break;
            }
        }

        if (block.successors.empty()) {
            add(kBufferAccessOp_End, 0, {}, {}, {});
        } else if (block.successors.size() == 2) {
            targets_to_patch.emplace_back(uint32_t(out_program.code.size()), 2);
            targets_to_patch.emplace_back(uint32_t(out_program.code.size()), 3);
            add(kBufferAccessOp_Branch, 0, block.condition, Immediate(block.successors[0]), Immediate(block.successors[1]));
        } else if (order_i + 1 == cf.order.size() || cf.order[order_i + 1] != block.successors[0]) {
            targets_to_patch.emplace_back(uint32_t(out_program.code.size()), 1);
            add(kBufferAccessOp_Jump, 0, Immediate(block.successors[0]), {}, {});
        }
    }

    for (const auto& [instruction, index] : targets_to_patch) {
        uint32_t& target = out_program.code[instruction][index];
        target = block_positions[target];
    }
}

bool BufferAccessProgramBuilder::Finish(BufferAccessProgram& out_program) {
    if (IsTooLarge()) {
        return false;
    }

    ControlFlow cf = AnalyzeControlFlow();
    FindOverwrittenLoads(cf);
    RemoveUnknown(cf);

    cf = AnalyzeControlFlow();
    RemoveUnused(cf);

    cf = AnalyzeControlFlow();
    const bool has_checks = std::any_of(cf.order.begin(), cf.order.end(), [this](uint32_t b) {
        const std::vector<Instruction>& instructions = blocks_[b].instructions;
        return std::any_of(instructions.begin(), instructions.end(),
                           [](const Instruction& inst) { return inst.opcode == shader::kBufferAccessOp_Check; });
    });
    if (!has_checks) {
        return true;
    }

    if (!AllocateRegisters(cf)) {
        return false;
    }
    Encode(cf, out_program);
    return true;
}

}  // namespace spirv
}  // namespace gpuav
