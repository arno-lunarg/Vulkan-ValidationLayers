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

#include "buffer_access_pass.h"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>
#include <cstring>
#include <iostream>

#include "containers/container_utils.h"
#include "generated/spirv_grammar_helper.h"
#include "gpuav/shaders/validation_cmd/buffer_access.h"
#include "module.h"

namespace gpuav {
namespace spirv {

// CLAUDE_COMMENT Values with more 32-bit scalars than this are not tracked. Example: large constant tables
static constexpr uint32_t kMaxScalars = 64;

BufferAccessPass::BufferAccessPass(Module& module) : Pass(module, kNullOffline) {
    for (const auto& import : module_.ext_inst_imports_) {
        if (strcmp(import->GetAsString(2), "GLSL.std.450") == 0) {
            glsl_std_450_id_ = import->ResultId();
        }
    }
}

void BufferAccessPass::PrintDebugInfo() const {
    const auto& programs = module_.out_status.host.buffer_access_programs;
    std::cout << "BufferAccessPass program size: " << (programs.empty() ? 0 : programs.back()->code.size()) << '\n';
}

// CLAUDE_COMMENT Most of shaders accessing buffers already have robustness turned on, or no buffer at all
bool BufferAccessPass::HasBufferToCheck() const {
    if (module_.interface_.instrumentation_dsl.set_index_to_bindings_layout_lut.empty()) {
        return false;
    }
    for (const auto& inst : module_.types_values_constants_) {
        const Variable* variable = type_manager_.FindVariableById(inst->ResultId());
        if (variable && variable->IsDescriptor() &&
            IsValueIn(variable->StorageClass(), {spv::StorageClassUniform, spv::StorageClassStorageBuffer})) {
            return true;
        }
    }
    return false;
}

void BufferAccessPass::FindLocalSize(BufferAccessProgram& program) const {
    for (const auto& inst : module_.execution_modes_) {
        if (inst->Word(1) != module_.target_entry_point_id_) {
            continue;
        }
        for (uint32_t i = 0; i < 3; ++i) {
            if (inst->Word(2) == spv::ExecutionModeLocalSize) {
                program.local_size[i] = inst->Word(3 + i);
            } else if (inst->Word(2) == spv::ExecutionModeLocalSizeId) {
                program.local_size[i] = type_manager_.FindConstantById(inst->Word(3 + i))->GetValueUint32();
            }
        }
    }

    // CLAUDE_COMMENT Has precedence over execution modes
    for (const auto& inst : module_.annotations_) {
        if (inst->Opcode() != spv::OpDecorate || inst->Word(2) != spv::DecorationBuiltIn ||
            inst->Word(3) != spv::BuiltInWorkgroupSize) {
            continue;
        }
        const Constant* workgroup_size = type_manager_.FindConstantById(inst->Word(1));
        if (workgroup_size && workgroup_size->inst_.Opcode() == spv::OpConstantComposite) {
            for (uint32_t i = 0; i < 3; ++i) {
                program.local_size[i] = type_manager_.FindConstantById(workgroup_size->inst_.Word(3 + i))->GetValueUint32();
            }
        }
    }
}

bool BufferAccessPass::Instrument() {
    if (!HasBufferToCheck()) {
        return false;
    }

    // CLAUDE_COMMENT First block is kept to initialize global variables
    const uint32_t init_block = builder_.NewBlock();
    const uint32_t first_block = builder_.NewBlock();
    builder_.SetCurrentBlock(init_block);
    builder_.Jump(first_block);
    builder_.SetCurrentBlock(first_block);

    Frame frame;
    frame.is_entry_point = true;
    for (const Function& function : module_.functions_) {
        if (function.id_ == module_.target_entry_point_id_) {
            frame.function = &function;
        }
    }
    if (!frame.function) {
        return false;
    }
    AddFunction(frame);

    auto program = std::make_shared<BufferAccessProgram>();
    if (!builder_.Finish(*program)) {
        module_.InternalWarning("GPUAV-Buffer-Access-Too-Complex",
                                "This shader is too complex to find the offsets of its storage/uniform buffers accesses, they will "
                                "not be validated.");
        return false;
    }
    if (!program->code.empty()) {
        program->shader_id = module_.interface_.unique_shader_id;
        program->stage = module_.interface_.entry_point_stage;
        FindLocalSize(*program);
        module_.out_status.host.buffer_access_programs.emplace_back(std::move(program));
    }

    return false;  // CLAUDE_COMMENT Shader was not modified
}

void BufferAccessPass::AddFunction(Frame& frame) {
    // CLAUDE_COMMENT Blocks can be referenced before being defined
    for (const auto& block : frame.function->blocks_) {
        frame.first_blocks[block->GetLabelId()] = builder_.NewBlock();
    }
    builder_.Jump(frame.first_blocks[frame.function->blocks_.front()->GetLabelId()]);

    for (const auto& block : frame.function->blocks_) {
        if (builder_.IsTooLarge()) {
            return;
        }
        builder_.SetCurrentBlock(frame.first_blocks[block->GetLabelId()]);

        for (const auto& inst : block->instructions_) {
            // CLAUDE_COMMENT Terminator is always last
            if (inst == block->instructions_.back()) {
                frame.last_blocks[block->GetLabelId()] = builder_.CurrentBlock();
                AddTerminator(frame, *inst);
            } else {
                AddInstruction(frame, *inst);
            }
        }
    }

    // CLAUDE_COMMENT Now that all values are known, write OpPhi operands at the end of the corresponding blocks
    for (const Frame::Phi& phi : frame.phis) {
        for (uint32_t word = 3; word + 1 < phi.inst->Length(); word += 2) {
            const auto last_block = frame.last_blocks.find(phi.inst->Word(word + 1));
            if (last_block == frame.last_blocks.end()) {
                continue;
            }
            const Value value = GetValue(frame, phi.inst->Word(word));
            for (uint32_t i = 0; i < phi.slot_count; ++i) {
                builder_.StoreSlotAtBlockEnd(last_block->second, phi.first_slot + i,
                                             i < value.size() ? value[i] : BufferAccessProgramBuilder::Unknown());
            }
        }
    }
}

void BufferAccessPass::AddTerminator(Frame& frame, const Instruction& inst) {
    switch (inst.Opcode()) {
        case spv::OpBranch:
            builder_.Jump(frame.first_blocks[inst.Word(1)]);
            break;
        case spv::OpBranchConditional: {
            const Value condition = GetValue(frame, inst.Word(1));
            builder_.Branch(condition[0], frame.first_blocks[inst.Word(2)], frame.first_blocks[inst.Word(3)]);
        } break;
        case spv::OpSwitch: {
            // CLAUDE_COMMENT Turn it into a list of "if (selector == case)"
            const uint32_t selector_type = GetTypeOf(frame, inst.Word(1));
            const Type* type = type_manager_.FindTypeById(selector_type);
            const uint32_t literal_words = type && type->Is64Bit() ? 2 : 1;
            const Operand selector = GetValue(frame, inst.Word(1))[0];
            for (uint32_t word = 3; word + literal_words < inst.Length(); word += literal_words + 1) {
                const Operand condition = BufferAccessProgramBuilder::IsUnknown(selector)
                                              ? selector
                                              : builder_.Emit(shader::kBufferAccessOp_IEqual, selector,
                                                              BufferAccessProgramBuilder::Immediate(inst.Word(word)));
                const uint32_t next_block = builder_.NewBlock();
                builder_.Branch(condition, frame.first_blocks[inst.Word(word + literal_words)], next_block);
                builder_.SetCurrentBlock(next_block);
            }
            builder_.Jump(frame.first_blocks[inst.Word(2)]);
        } break;
        case spv::OpReturnValue: {
            const Value value = GetValue(frame, inst.Word(1));
            for (uint32_t i = 0; i < frame.return_slot_count && i < value.size(); ++i) {
                builder_.StoreSlot(frame.return_slot + i, value[i]);
            }
            builder_.Jump(frame.return_block);
        } break;
        case spv::OpReturn:
            if (frame.is_entry_point) {
                builder_.End();
            } else {
                builder_.Jump(frame.return_block);
            }
            break;
        default:
            // CLAUDE_COMMENT OpKill, OpUnreachable, OpEmitMeshTasksEXT...
            builder_.End();
            break;
    }
}

void BufferAccessPass::AddFunctionCall(Frame& frame, const Instruction& inst) {
    frame.values[inst.ResultId()] = UnknownValue(inst.TypeId());

    Frame callee;
    for (const Function& function : module_.functions_) {
        if (function.id_ == inst.Word(3)) {
            callee.function = &function;
        }
    }
    if (!callee.function || callee.function->blocks_.empty()) {
        return;
    }

    uint32_t argument_word = 4;
    for (const auto& parameter : callee.function->pre_block_inst_) {
        if (parameter->Opcode() != spv::OpFunctionParameter) {
            continue;
        }
        const uint32_t argument_id = inst.Word(argument_word++);
        const Pointer pointer = GetPointer(frame, argument_id);
        if (pointer.kind != Pointer::Unknown) {
            callee.pointers[parameter->ResultId()] = pointer;
        } else {
            callee.values[parameter->ResultId()] = GetValue(frame, argument_id);
        }
    }

    callee.return_block = builder_.NewBlock();
    callee.return_slot_count = GetScalarCount(inst.TypeId());
    callee.return_slot = builder_.NewSlots(callee.return_slot_count);
    AddFunction(callee);

    builder_.SetCurrentBlock(callee.return_block);
    Value& value = frame.values[inst.ResultId()];
    for (uint32_t i = 0; i < callee.return_slot_count; ++i) {
        value[i] = builder_.LoadSlot(callee.return_slot + i);
    }
}

bool BufferAccessPass::Is32Bit(uint32_t type_id) const {
    const Type* type = type_manager_.FindTypeById(type_id);
    if (!type) {
        return false;
    }
    if (type->spv_type_ == SpvType::kVector || type->spv_type_ == SpvType::kMatrix) {
        return Is32Bit(type->inst_.Word(2));
    }
    return type->spv_type_ == SpvType::kBool ||
           ((type->spv_type_ == SpvType::kInt || type->spv_type_ == SpvType::kFloat) && type->meta_.scalar.bit_width == 32);
}

uint32_t BufferAccessPass::GetScalarCount(uint32_t type_id) {
    auto it = scalar_counts_.find(type_id);
    if (it != scalar_counts_.end()) {
        return it->second;
    }

    // CLAUDE_COMMENT Anything not 32-bit is represented by a single unknown value
    uint64_t count = 1;
    if (const Type* type = type_manager_.FindTypeById(type_id)) {
        switch (type->spv_type_) {
            case SpvType::kVoid:
            case SpvType::kRuntimeArray:
                count = 0;
                break;
            case SpvType::kVector:
                count = type->meta_.vector.component_count;
                break;
            case SpvType::kMatrix:
                count = uint64_t(type->meta_.matrix.component_count) * GetScalarCount(type->inst_.Word(2));
                break;
            case SpvType::kArray:
                count = uint64_t(type->meta_.array.length) * GetScalarCount(type->inst_.Word(2));
                break;
            case SpvType::kStruct:
                count = 0;
                for (uint32_t word = 2; word < type->inst_.Length(); ++word) {
                    const uint32_t member_count = GetScalarCount(type->inst_.Word(word));
                    if (member_count == 0) {
                        count = 0;
                        break;
                    }
                    count += member_count;
                }
                break;
            default:
                break;
        }
    }
    if (count > kMaxScalars) {
        count = 0;
    }
    scalar_counts_[type_id] = uint32_t(count);
    return uint32_t(count);
}

uint32_t BufferAccessPass::GetTypeOf(const Frame& frame, uint32_t id) const {
    if (const Instruction* inst = frame.function->FindInstruction(id)) {
        return inst->TypeId();
    }
    if (const Constant* constant = type_manager_.FindConstantById(id)) {
        return constant->type_.Id();
    }
    for (const auto& inst : frame.function->pre_block_inst_) {
        if (inst->ResultId() == id) {
            return inst->TypeId();
        }
    }
    return 0;
}

uint32_t BufferAccessPass::GetScalarIndex(uint32_t& type_id, const Instruction& inst, uint32_t first_index_word) {
    uint32_t scalar_index = 0;
    for (uint32_t word = first_index_word; word < inst.Length(); ++word) {
        const uint32_t index = inst.Word(word);
        const Type* type = type_manager_.FindTypeById(type_id);
        if (type->spv_type_ == SpvType::kStruct) {
            for (uint32_t i = 0; i < index; ++i) {
                scalar_index += GetScalarCount(type->inst_.Word(2 + i));
            }
            type_id = type->inst_.Word(2 + index);
        } else {
            type_id = type->inst_.Word(2);
            scalar_index += index * GetScalarCount(type_id);
        }
    }
    return scalar_index;
}

BufferAccessPass::Value BufferAccessPass::UnknownValue(uint32_t type_id) {
    return Value(GetScalarCount(type_id), BufferAccessProgramBuilder::Unknown());
}

void BufferAccessPass::AddConstant(uint32_t id, Value& value) {
    const Constant* constant = type_manager_.FindConstantById(id);
    if (!constant) {
        value.emplace_back(BufferAccessProgramBuilder::Unknown());  // CLAUDE_COMMENT OpUndef
        return;
    }
    const uint32_t opcode = constant->inst_.Opcode();
    if (opcode == spv::OpConstantComposite) {
        for (uint32_t word = 3; word < constant->inst_.Length(); ++word) {
            const uint32_t member_id = constant->inst_.Word(word);
            if (type_manager_.IsUndef(member_id)) {
                const Value unknown = UnknownValue(constant->type_.inst_.Word(2));
                value.insert(value.end(), unknown.begin(), unknown.end());
            } else {
                AddConstant(member_id, value);
            }
        }
    } else if (opcode == spv::OpConstantNull) {
        value.insert(value.end(), GetScalarCount(constant->type_.Id()), BufferAccessProgramBuilder::Immediate(0));
    } else if (opcode == spv::OpConstantTrue || opcode == spv::OpConstantFalse) {
        value.emplace_back(BufferAccessProgramBuilder::Immediate(opcode == spv::OpConstantTrue));
    } else if (opcode == spv::OpConstant && Is32Bit(constant->type_.Id())) {
        value.emplace_back(BufferAccessProgramBuilder::Immediate(constant->inst_.Word(3)));
    } else {
        value.emplace_back(BufferAccessProgramBuilder::Unknown());
    }
}

// CLAUDE_COMMENT Always has at least one element, to not have to check for it when a scalar is expected
BufferAccessPass::Value BufferAccessPass::GetValue(const Frame& frame, uint32_t id) {
    const auto it = frame.values.find(id);
    if (it != frame.values.end()) {
        return it->second.empty() ? Value{BufferAccessProgramBuilder::Unknown()} : it->second;
    }

    const Constant* constant = type_manager_.FindConstantById(id);
    if (constant && GetScalarCount(constant->type_.Id()) != 0) {
        Value value;
        AddConstant(id, value);
        return value;
    }
    return {BufferAccessProgramBuilder::Unknown()};
}

BufferAccessPass::Operand BufferAccessPass::GetIndex(const Frame& frame, uint32_t id) {
    // CLAUDE_COMMENT Constant indexes can have any bit width
    const Constant* constant = type_manager_.FindConstantById(id);
    if (constant && !constant->is_spec_constant_) {
        return BufferAccessProgramBuilder::Immediate(constant->GetValueUint32());
    }
    return GetValue(frame, id)[0];
}

const BufferAccessPass::MemberLayout& BufferAccessPass::GetMemberLayout(uint32_t struct_id, uint32_t member) {
    auto [it, inserted] = member_layouts_.try_emplace(uint64_t(struct_id) << 32 | member);
    if (inserted) {
        for (const auto& inst : module_.annotations_) {
            if (inst->Opcode() != spv::OpMemberDecorate || inst->Word(1) != struct_id || inst->Word(2) != member) {
                continue;
            }
            if (inst->Word(3) == spv::DecorationOffset) {
                it->second.offset = inst->Word(4);
            } else if (inst->Word(3) == spv::DecorationMatrixStride) {
                it->second.matrix_stride = inst->Word(4);
            } else if (inst->Word(3) == spv::DecorationColMajor) {
                it->second.col_major = true;
            }
        }
    }
    return it->second;
}

uint32_t BufferAccessPass::GetArrayStride(uint32_t type_id) {
    auto [it, inserted] = array_strides_.try_emplace(type_id, 0);
    if (inserted) {
        if (const Instruction* decoration = GetDecoration(type_id, spv::DecorationArrayStride)) {
            it->second = decoration->Word(3);
        }
    }
    return it->second;
}

BufferAccessPass::Pointer BufferAccessPass::GetPointer(const Frame& frame, uint32_t id) {
    const auto it = frame.pointers.find(id);
    if (it != frame.pointers.end()) {
        return it->second;
    }

    const auto variable_it = variables_.find(id);
    if (variable_it != variables_.end()) {
        return variable_it->second;
    }
    const Variable* variable = type_manager_.FindVariableById(id);
    if (!variable) {
        return {};
    }
    const Pointer pointer = GetVariablePointer(*variable);
    variables_[id] = pointer;
    return pointer;
}

BufferAccessPass::Pointer BufferAccessPass::GetVariablePointer(const Variable& variable) {
    Pointer pointer;
    if (variable.inst_.Opcode() == spv::OpUntypedVariableKHR) {
        pointer.type_id = variable.inst_.Length() > 4 ? variable.inst_.Word(4) : 0;
    } else if (variable.type_.spv_type_ == SpvType::kPointer) {
        pointer.type_id = variable.type_.inst_.Word(3);
    }

    switch (variable.StorageClass()) {
        case spv::StorageClassPrivate: {
            pointer.kind = Pointer::Slots;
            pointer.slot_count = GetScalarCount(pointer.type_id);
            pointer.first_slot = builder_.NewSlots(pointer.slot_count);
            if (variable.inst_.Length() > 4 && pointer.slot_count != 0) {
                Value initializer;
                AddConstant(variable.inst_.Word(4), initializer);
                for (uint32_t i = 0; i < pointer.slot_count && i < initializer.size(); ++i) {
                    builder_.StoreSlotAtBlockEnd(0, pointer.first_slot + i, initializer[i]);
                }
            }
        } break;

        case spv::StorageClassPushConstant:
            pointer.kind = Pointer::PushConstant;
            break;

        case spv::StorageClassInput: {
            const Instruction* decoration = GetDecoration(variable.Id(), spv::DecorationBuiltIn);
            if (!decoration) {
                break;
            }
            pointer.kind = Pointer::BuiltIn;
            switch (decoration->Word(3)) {
                case spv::BuiltInVertexIndex:
                    pointer.built_in = shader::kBufferAccessBuiltIn_VertexIndex;
                    break;
                case spv::BuiltInInstanceIndex:
                    pointer.built_in = shader::kBufferAccessBuiltIn_InstanceIndex;
                    break;
                case spv::BuiltInBaseVertex:
                    pointer.built_in = shader::kBufferAccessBuiltIn_BaseVertex;
                    break;
                case spv::BuiltInBaseInstance:
                    pointer.built_in = shader::kBufferAccessBuiltIn_BaseInstance;
                    break;
                case spv::BuiltInDrawIndex:
                    pointer.built_in = shader::kBufferAccessBuiltIn_DrawIndex;
                    break;
                case spv::BuiltInGlobalInvocationId:
                    pointer.built_in = shader::kBufferAccessBuiltIn_GlobalInvocationId;
                    break;
                case spv::BuiltInLocalInvocationId:
                    pointer.built_in = shader::kBufferAccessBuiltIn_LocalInvocationId;
                    break;
                case spv::BuiltInWorkgroupId:
                    pointer.built_in = shader::kBufferAccessBuiltIn_WorkgroupId;
                    break;
                case spv::BuiltInLocalInvocationIndex:
                    pointer.built_in = shader::kBufferAccessBuiltIn_LocalInvocationIndex;
                    break;
                case spv::BuiltInNumWorkgroups:
                    pointer.built_in = shader::kBufferAccessBuiltIn_NumWorkgroups;
                    break;
                default:
                    pointer.kind = Pointer::Unknown;
                    break;
            }
        } break;

        case spv::StorageClassUniform:
        case spv::StorageClassStorageBuffer: {
            const auto& layout_lut = module_.interface_.instrumentation_dsl.set_index_to_bindings_layout_lut;
            const uint32_t set = variable.interface_.set;
            const uint32_t binding = variable.interface_.binding;
            if (!variable.IsDescriptor() || variable.interface_.IsHeap() || set >= layout_lut.size() ||
                set >= uint32_t(shader::kDebugInputBindlessMaxDescSets) || binding >= layout_lut[set].size()) {
                break;
            }
            const Type* type = type_manager_.FindTypeById(pointer.type_id);
            if (!type) {
                break;
            }
            pointer.kind = Pointer::Buffer;
            pointer.is_descriptor_array = type->IsArray();

            const BindingLayout& binding_layout = layout_lut[set][binding];
            BufferAccessProgramBuilder::Buffer buffer;
            buffer.set = set;
            buffer.binding = binding;
            buffer.start = binding_layout.start;
            buffer.count = binding_layout.count;
            buffer.variable_count = binding_layout.variable_count;
            buffer.dynamic = binding_layout.dynamic;
            buffer.dynamic_start = binding_layout.dynamic_start;
            pointer.buffer = builder_.GetBuffer(buffer);

            // CLAUDE_COMMENT A SPIR-V 1.0 SSBO is in the Uniform storage class
            const uint32_t block_type_id = type->IsArray() ? type->inst_.Word(2) : type->Id();
            const bool is_uniform_buffer =
                variable.StorageClass() == spv::StorageClassUniform && !GetDecoration(block_type_id, spv::DecorationBufferBlock);
            const bool has_robustness =
                is_uniform_buffer ? module_.interface_.robustness.uniform_buffer : module_.interface_.robustness.storage_buffer;
            // CLAUDE_COMMENT TODO - Currently we mark runtime arrays as "bindless"
            pointer.is_checked = !has_robustness && type->spv_type_ != SpvType::kRuntimeArray;
        } break;

        default:
            break;
    }
    return pointer;
}

void BufferAccessPass::Offset(Pointer& pointer, Operand index, uint32_t stride) {
    if (!index.is_register) {
        pointer.constant_offset += index.value * stride;
        return;
    }
    const Operand offset = builder_.Emit(shader::kBufferAccessOp_IMul, index, BufferAccessProgramBuilder::Immediate(stride));
    pointer.offset = builder_.Emit(shader::kBufferAccessOp_IAdd, pointer.offset, offset);
}

void BufferAccessPass::AddAccessChain(Frame& frame, const Instruction& inst) {
    uint32_t word = 3;
    uint32_t base_type_id = 0;
    if (inst.IsUntypedAccessChain()) {
        base_type_id = inst.Word(word++);
    }
    Pointer pointer = GetPointer(frame, inst.Word(word++));
    if (pointer.kind == Pointer::Unknown) {
        return;
    }
    if (base_type_id != 0) {
        pointer.type_id = base_type_id;
    }
    const bool in_memory = pointer.kind == Pointer::Buffer || pointer.kind == Pointer::PushConstant;

    for (; word < inst.Length(); ++word) {
        const Operand index = GetIndex(frame, inst.Word(word));
        const Type* type = type_manager_.FindTypeById(pointer.type_id);
        if (!type) {
            return;
        }
        pointer.has_access_chain = true;

        if (pointer.is_descriptor_array) {
            pointer.is_descriptor_array = false;
            pointer.desc_index = index;
            pointer.type_id = type->inst_.Word(2);
            continue;
        }

        switch (type->spv_type_) {
            case SpvType::kStruct: {
                const uint32_t member = index.value;
                if (in_memory) {
                    const MemberLayout& layout = GetMemberLayout(pointer.type_id, member);
                    pointer.constant_offset += layout.offset;
                    pointer.matrix_stride = layout.matrix_stride;
                    pointer.col_major = layout.col_major;
                    pointer.in_matrix = false;
                } else {
                    for (uint32_t i = 0; i < member; ++i) {
                        pointer.constant_offset += GetScalarCount(type->inst_.Word(2 + i));
                    }
                }
                pointer.type_id = type->inst_.Word(2 + member);
            } break;
            case SpvType::kArray:
            case SpvType::kRuntimeArray:
                Offset(pointer, index, in_memory ? GetArrayStride(pointer.type_id) : GetScalarCount(type->inst_.Word(2)));
                pointer.type_id = type->inst_.Word(2);
                break;
            case SpvType::kMatrix: {
                const uint32_t vector_type_id = type->inst_.Word(2);
                uint32_t stride = GetScalarCount(vector_type_id);
                if (in_memory) {
                    const uint32_t scalar_type_id = type_manager_.FindTypeById(vector_type_id)->inst_.Word(2);
                    stride = pointer.col_major ? pointer.matrix_stride : FindTypeByteSize(scalar_type_id);
                }
                Offset(pointer, index, stride);
                pointer.type_id = vector_type_id;
                pointer.in_matrix = true;
            } break;
            case SpvType::kVector: {
                const uint32_t scalar_type_id = type->inst_.Word(2);
                uint32_t stride = 1;
                if (in_memory) {
                    // CLAUDE_COMMENT In a row major matrix, components of a column are not next to each other
                    stride = pointer.in_matrix && !pointer.col_major ? pointer.matrix_stride : FindTypeByteSize(scalar_type_id);
                }
                Offset(pointer, index, stride);
                pointer.type_id = scalar_type_id;
                pointer.in_matrix = false;
            } break;
            default:
                return;
        }
    }
    frame.pointers[inst.ResultId()] = pointer;
}

// CLAUDE_COMMENT |pointer| is updated while going through the members of the type, until a scalar is reached
void BufferAccessPass::LoadMemory(const Pointer& pointer, uint32_t type_id, Value& value) {
    const Type* type = type_manager_.FindTypeById(type_id);
    Pointer member = pointer;
    switch (type->spv_type_) {
        case SpvType::kStruct:
            for (uint32_t i = 0; i < type->inst_.Length() - 2; ++i) {
                const MemberLayout& layout = GetMemberLayout(type_id, i);
                member.constant_offset = pointer.constant_offset + layout.offset;
                member.matrix_stride = layout.matrix_stride;
                member.col_major = layout.col_major;
                member.in_matrix = false;
                LoadMemory(member, type->inst_.Word(2 + i), value);
            }
            break;
        case SpvType::kArray:
            for (uint32_t i = 0; i < type->meta_.array.length; ++i) {
                member.constant_offset = pointer.constant_offset + i * GetArrayStride(type_id);
                LoadMemory(member, type->inst_.Word(2), value);
            }
            break;
        case SpvType::kMatrix: {
            const uint32_t scalar_type_id = type_manager_.FindTypeById(type->inst_.Word(2))->inst_.Word(2);
            const uint32_t stride = pointer.col_major ? pointer.matrix_stride : FindTypeByteSize(scalar_type_id);
            member.in_matrix = true;
            for (uint32_t i = 0; i < type->meta_.matrix.component_count; ++i) {
                member.constant_offset = pointer.constant_offset + i * stride;
                LoadMemory(member, type->inst_.Word(2), value);
            }
        } break;
        case SpvType::kVector: {
            const uint32_t scalar_type_id = type->inst_.Word(2);
            const uint32_t stride =
                pointer.in_matrix && !pointer.col_major ? pointer.matrix_stride : FindTypeByteSize(scalar_type_id);
            for (uint32_t i = 0; i < type->meta_.vector.component_count; ++i) {
                member.constant_offset = pointer.constant_offset + i * stride;
                LoadMemory(member, scalar_type_id, value);
            }
        } break;
        default:
            if (!Is32Bit(type_id)) {
                value.emplace_back(BufferAccessProgramBuilder::Unknown());
            } else if (pointer.kind == Pointer::PushConstant) {
                value.emplace_back(builder_.Emit(shader::kBufferAccessOp_LoadPushConstant, pointer.offset,
                                                 BufferAccessProgramBuilder::Immediate(pointer.constant_offset)));
            } else {
                value.emplace_back(
                    builder_.LoadBuffer(pointer.buffer, pointer.desc_index, pointer.offset, pointer.constant_offset));
            }
            break;
    }
}

BufferAccessPass::Value BufferAccessPass::Load(const Pointer& pointer, uint32_t type_id) {
    Value value = UnknownValue(type_id);
    if (value.empty()) {
        return value;
    }

    switch (pointer.kind) {
        case Pointer::Unknown:
            break;
        case Pointer::BuiltIn:
            if (pointer.offset.is_register) {
                break;
            }
            for (uint32_t i = 0; i < value.size(); ++i) {
                value[i] = builder_.Emit(shader::kBufferAccessOp_LoadBuiltIn,
                                         BufferAccessProgramBuilder::Immediate(pointer.built_in + pointer.constant_offset + i));
            }
            break;
        case Pointer::Slots:
            for (uint32_t i = 0; i < value.size() && pointer.slot_count != 0; ++i) {
                const Operand index = builder_.Emit(shader::kBufferAccessOp_IAdd, pointer.offset,
                                                    BufferAccessProgramBuilder::Immediate(pointer.constant_offset + i));
                if (!BufferAccessProgramBuilder::IsUnknown(index)) {
                    value[i] = builder_.LoadSlotIndexed(pointer.first_slot, pointer.slot_count, index);
                }
            }
            break;
        case Pointer::Buffer:
        case Pointer::PushConstant:
            if (!pointer.is_descriptor_array) {
                value.clear();
                LoadMemory(pointer, type_id, value);
            }
            break;
    }
    return value;
}

void BufferAccessPass::Store(const Pointer& pointer, const Value& value) {
    if (pointer.kind == Pointer::Buffer) {
        builder_.StoreBuffer(pointer.buffer);
    } else if (pointer.kind == Pointer::Slots && pointer.slot_count != 0) {
        for (uint32_t i = 0; i < value.size(); ++i) {
            const Operand index = builder_.Emit(shader::kBufferAccessOp_IAdd, pointer.offset,
                                                BufferAccessProgramBuilder::Immediate(pointer.constant_offset + i));
            builder_.StoreSlotIndexed(pointer.first_slot, pointer.slot_count, index, value[i]);
        }
    }
}

void BufferAccessPass::Check(const Pointer& pointer, uint32_t type_id, const Instruction& inst) {
    // CLAUDE_COMMENT Without access chain, it is not clear if it should be considered as an access at offset zero
    // https://github.com/KhronosGroup/Vulkan-ValidationLayers/issues/12618
    if (pointer.kind != Pointer::Buffer || !pointer.is_checked || !pointer.has_access_chain || pointer.is_descriptor_array) {
        return;
    }

    uint32_t byte_size = 0;
    if (pointer.matrix_stride != 0) {
        byte_size = FindTypeByteSize(type_id, pointer.matrix_stride, pointer.col_major, pointer.in_matrix);
    } else {
        auto [it, inserted] = byte_sizes_.try_emplace(type_id, 0);
        if (inserted) {
            it->second = FindTypeByteSize(type_id);
        }
        byte_size = it->second;
    }
    builder_.Check(pointer.buffer, pointer.desc_index, pointer.offset, pointer.constant_offset + byte_size - 1,
                   inst.GetPositionOffset());
}

BufferAccessPass::Value BufferAccessPass::AddBinary(const Instruction& inst, const Value& a, const Value& b) {
    using namespace shader;
    uint32_t opcode = 0;
    bool swap = false;
    // CLAUDE_COMMENT Unordered comparisons are the opposite of an ordered one: true if an operand is NaN
    bool negate = false;
    switch (inst.Opcode()) {
        // CLAUDE_COMMENT clang-format off
        case spv::OpIAdd:
            opcode = kBufferAccessOp_IAdd;
            break;
        case spv::OpISub:
            opcode = kBufferAccessOp_ISub;
            break;
        case spv::OpIMul:
            opcode = kBufferAccessOp_IMul;
            break;
        case spv::OpUDiv:
            opcode = kBufferAccessOp_UDiv;
            break;
        case spv::OpSDiv:
            opcode = kBufferAccessOp_SDiv;
            break;
        case spv::OpUMod:
            opcode = kBufferAccessOp_UMod;
            break;
        case spv::OpSRem:
            opcode = kBufferAccessOp_SRem;
            break;
        case spv::OpSMod:
            opcode = kBufferAccessOp_SMod;
            break;
        case spv::OpShiftLeftLogical:
            opcode = kBufferAccessOp_ShiftLeft;
            break;
        case spv::OpShiftRightLogical:
            opcode = kBufferAccessOp_ShiftRight;
            break;
        case spv::OpShiftRightArithmetic:
            opcode = kBufferAccessOp_ShiftRightArithmetic;
            break;
        case spv::OpBitwiseAnd:
        case spv::OpLogicalAnd:
            opcode = kBufferAccessOp_And;
            break;
        case spv::OpBitwiseOr:
        case spv::OpLogicalOr:
            opcode = kBufferAccessOp_Or;
            break;
        case spv::OpBitwiseXor:
            opcode = kBufferAccessOp_Xor;
            break;
        case spv::OpIEqual:
        case spv::OpLogicalEqual:
            opcode = kBufferAccessOp_IEqual;
            break;
        case spv::OpINotEqual:
        case spv::OpLogicalNotEqual:
            opcode = kBufferAccessOp_INotEqual;
            break;
        case spv::OpULessThan:
            opcode = kBufferAccessOp_ULess;
            break;
        case spv::OpUGreaterThan:
            opcode = kBufferAccessOp_ULess;
            swap = true;
            break;
        case spv::OpULessThanEqual:
            opcode = kBufferAccessOp_ULessEqual;
            break;
        case spv::OpUGreaterThanEqual:
            opcode = kBufferAccessOp_ULessEqual;
            swap = true;
            break;
        case spv::OpSLessThan:
            opcode = kBufferAccessOp_SLess;
            break;
        case spv::OpSGreaterThan:
            opcode = kBufferAccessOp_SLess;
            swap = true;
            break;
        case spv::OpSLessThanEqual:
            opcode = kBufferAccessOp_SLessEqual;
            break;
        case spv::OpSGreaterThanEqual:
            opcode = kBufferAccessOp_SLessEqual;
            swap = true;
            break;
        case spv::OpFAdd:
            opcode = kBufferAccessOp_FAdd;
            break;
        case spv::OpFSub:
            opcode = kBufferAccessOp_FSub;
            break;
        case spv::OpFMul:
        case spv::OpVectorTimesScalar:
            opcode = kBufferAccessOp_FMul;
            break;
        case spv::OpFDiv:
            opcode = kBufferAccessOp_FDiv;
            break;
        case spv::OpFOrdEqual:
            opcode = kBufferAccessOp_FEqual;
            break;
        case spv::OpFUnordNotEqual:
            opcode = kBufferAccessOp_FEqual;
            negate = true;
            break;
        case spv::OpFOrdLessThan:
            opcode = kBufferAccessOp_FLess;
            break;
        case spv::OpFOrdGreaterThan:
            opcode = kBufferAccessOp_FLess;
            swap = true;
            break;
        case spv::OpFOrdLessThanEqual:
            opcode = kBufferAccessOp_FLessEqual;
            break;
        case spv::OpFOrdGreaterThanEqual:
            opcode = kBufferAccessOp_FLessEqual;
            swap = true;
            break;
        case spv::OpFUnordGreaterThanEqual:
            opcode = kBufferAccessOp_FLess;
            negate = true;
            break;
        case spv::OpFUnordLessThanEqual:
            opcode = kBufferAccessOp_FLess;
            swap = true;
            negate = true;
            break;
        case spv::OpFUnordGreaterThan:
            opcode = kBufferAccessOp_FLessEqual;
            negate = true;
            break;
        case spv::OpFUnordLessThan:
            opcode = kBufferAccessOp_FLessEqual;
            swap = true;
            negate = true;
            break;
        default:
            break;
            // CLAUDE_COMMENT clang-format on
    }

    Value value = UnknownValue(inst.TypeId());
    if (opcode == 0 || !Is32Bit(inst.TypeId())) {
        return value;
    }
    for (uint32_t i = 0; i < value.size(); ++i) {
        const Operand component_a = i < a.size() ? a[i] : a[0];
        const Operand component_b = i < b.size() ? b[i] : b[0];  // CLAUDE_COMMENT OpVectorTimesScalar
        value[i] = swap ? builder_.Emit(opcode, component_b, component_a) : builder_.Emit(opcode, component_a, component_b);
        if (negate) {
            value[i] = builder_.Emit(kBufferAccessOp_IEqual, value[i], BufferAccessProgramBuilder::Immediate(0));
        }
    }
    return value;
}

BufferAccessPass::Value BufferAccessPass::AddExtInst(Frame& frame, const Instruction& inst) {
    using namespace shader;
    Value value = UnknownValue(inst.TypeId());
    if (inst.Word(3) != glsl_std_450_id_ || !Is32Bit(inst.TypeId())) {
        return value;
    }

    uint32_t opcode = 0;
    uint32_t clamp_opcode = 0;
    switch (inst.Word(4)) {
        // CLAUDE_COMMENT clang-format off
        case GLSLstd450SAbs:
            opcode = kBufferAccessOp_SAbs;
            break;
        case GLSLstd450Floor:
            opcode = kBufferAccessOp_Floor;
            break;
        case GLSLstd450UMin:
            opcode = kBufferAccessOp_UMin;
            break;
        case GLSLstd450SMin:
            opcode = kBufferAccessOp_SMin;
            break;
        case GLSLstd450NMin:
        case GLSLstd450FMin:
            opcode = kBufferAccessOp_FMin;
            break;
        case GLSLstd450UMax:
            opcode = kBufferAccessOp_UMax;
            break;
        case GLSLstd450SMax:
            opcode = kBufferAccessOp_SMax;
            break;
        case GLSLstd450NMax:
        case GLSLstd450FMax:
            opcode = kBufferAccessOp_FMax;
            break;
        case GLSLstd450UClamp:
            opcode = kBufferAccessOp_UMax;
            clamp_opcode = kBufferAccessOp_UMin;
            break;
        case GLSLstd450SClamp:
            opcode = kBufferAccessOp_SMax;
            clamp_opcode = kBufferAccessOp_SMin;
            break;
        case GLSLstd450NClamp:
        case GLSLstd450FClamp:
            opcode = kBufferAccessOp_FMax;
            clamp_opcode = kBufferAccessOp_FMin;
            break;
        default:
            return value;
            // CLAUDE_COMMENT clang-format on
    }

    const Value a = GetValue(frame, inst.Word(5));
    const Value b = inst.Length() > 6 ? GetValue(frame, inst.Word(6)) : Value{Operand{}};
    const Value c = inst.Length() > 7 ? GetValue(frame, inst.Word(7)) : Value{Operand{}};
    for (uint32_t i = 0; i < value.size(); ++i) {
        value[i] = builder_.Emit(opcode, a[i < a.size() ? i : 0], b[i < b.size() ? i : 0]);
        if (clamp_opcode != 0) {
            value[i] = builder_.Emit(clamp_opcode, value[i], c[i < c.size() ? i : 0]);
        }
    }
    return value;
}

void BufferAccessPass::AddInstruction(Frame& frame, const Instruction& inst) {
    using namespace shader;
    const uint32_t opcode = inst.Opcode();

    auto unary = [&](uint32_t program_opcode) {
        const Value operand = GetValue(frame, inst.Word(3));
        Value value = UnknownValue(inst.TypeId());
        if (Is32Bit(inst.TypeId())) {
            for (uint32_t i = 0; i < value.size() && i < operand.size(); ++i) {
                value[i] = builder_.Emit(program_opcode, operand[i]);
            }
        }
        return value;
    };

    switch (opcode) {
        case spv::OpVariable: {
            Pointer pointer;
            pointer.kind = Pointer::Slots;
            pointer.type_id = type_manager_.FindTypeById(inst.TypeId())->inst_.Word(3);
            pointer.slot_count = GetScalarCount(pointer.type_id);
            pointer.first_slot = builder_.NewSlots(pointer.slot_count);
            frame.pointers[inst.ResultId()] = pointer;
            if (inst.Length() > 4) {
                Store(pointer, GetValue(frame, inst.Word(4)));
            }
        } break;

        case spv::OpPhi: {
            const uint32_t slot_count = GetScalarCount(inst.TypeId());
            const uint32_t first_slot = builder_.NewSlots(slot_count);
            frame.phis.emplace_back(Frame::Phi{&inst, first_slot, slot_count});
            Value value;
            for (uint32_t i = 0; i < slot_count; ++i) {
                value.emplace_back(builder_.LoadSlot(first_slot + i));
            }
            frame.values[inst.ResultId()] = value;
        } break;

        case spv::OpAccessChain:
        case spv::OpInBoundsAccessChain:
        case spv::OpUntypedAccessChainKHR:
        case spv::OpUntypedInBoundsAccessChainKHR:
            AddAccessChain(frame, inst);
            break;

        case spv::OpLoad: {
            const Pointer pointer = GetPointer(frame, inst.Word(3));
            Check(pointer, inst.TypeId(), inst);
            frame.values[inst.ResultId()] = Load(pointer, inst.TypeId());
        } break;

        case spv::OpStore: {
            const Pointer pointer = GetPointer(frame, inst.Word(1));
            if (pointer.kind == Pointer::Unknown) {
                break;
            }
            const uint32_t type_id = GetTypeOf(frame, inst.Word(2));
            Check(pointer, type_id != 0 ? type_id : pointer.type_id, inst);
            Store(pointer, GetValue(frame, inst.Word(2)));
        } break;

        case spv::OpCopyMemory: {
            const Pointer target = GetPointer(frame, inst.Word(1));
            const Pointer source = GetPointer(frame, inst.Word(2));
            const uint32_t type_id = source.type_id != 0 ? source.type_id : target.type_id;
            Check(source, type_id, inst);
            Check(target, type_id, inst);
            Store(target, Load(source, type_id));
        } break;

        case spv::OpCopyMemorySized: {
            const Pointer target = GetPointer(frame, inst.Word(1));
            Store(target, Value(target.slot_count, BufferAccessProgramBuilder::Unknown()));
        } break;

        case spv::OpUntypedArrayLengthKHR:
        case spv::OpArrayLength: {
            const bool is_untyped = opcode == spv::OpUntypedArrayLengthKHR;
            const Pointer pointer = GetPointer(frame, inst.Word(is_untyped ? 4 : 3));
            const uint32_t struct_id = is_untyped ? inst.Word(3) : pointer.type_id;
            const uint32_t member = inst.Word(is_untyped ? 5 : 4);
            Value& value = frame.values[inst.ResultId()];
            value = UnknownValue(inst.TypeId());
            if (pointer.kind != Pointer::Buffer || pointer.is_descriptor_array) {
                break;
            }
            const uint32_t array_type_id = type_manager_.FindTypeById(struct_id)->inst_.Word(2 + member);
            const Operand array_size =
                builder_.Emit(kBufferAccessOp_ISub, builder_.BufferSize(pointer.buffer, pointer.desc_index),
                              BufferAccessProgramBuilder::Immediate(GetMemberLayout(struct_id, member).offset));
            value[0] = builder_.Emit(kBufferAccessOp_UDiv, array_size,
                                     BufferAccessProgramBuilder::Immediate(GetArrayStride(array_type_id)));
        } break;

        case spv::OpFunctionCall:
            AddFunctionCall(frame, inst);
            break;

        case spv::OpCopyObject:
        case spv::OpCopyLogical: {
            const Pointer pointer = GetPointer(frame, inst.Word(3));
            if (pointer.kind != Pointer::Unknown) {
                frame.pointers[inst.ResultId()] = pointer;
            } else {
                frame.values[inst.ResultId()] = GetValue(frame, inst.Word(3));
            }
        } break;

        case spv::OpBitcast:
        case spv::OpUConvert:
        case spv::OpSConvert:
        case spv::OpFConvert: {
            // CLAUDE_COMMENT Nothing to do if both types are 32-bit
            Value& value = frame.values[inst.ResultId()];
            value = UnknownValue(inst.TypeId());
            const Value operand = GetValue(frame, inst.Word(3));
            if (Is32Bit(inst.TypeId()) && Is32Bit(GetTypeOf(frame, inst.Word(3))) && operand.size() == value.size()) {
                value = operand;
            }
        } break;

        case spv::OpSelect: {
            Value& value = frame.values[inst.ResultId()];
            value = UnknownValue(inst.TypeId());
            const Value condition = GetValue(frame, inst.Word(3));
            const Value true_value = GetValue(frame, inst.Word(4));
            const Value false_value = GetValue(frame, inst.Word(5));
            for (uint32_t i = 0; i < value.size() && i < true_value.size() && i < false_value.size(); ++i) {
                value[i] =
                    builder_.Emit(kBufferAccessOp_Select, condition[i < condition.size() ? i : 0], true_value[i], false_value[i]);
            }
        } break;

        case spv::OpCompositeConstruct: {
            Value value;
            for (uint32_t word = 3; word < inst.Length(); ++word) {
                const Value member = GetValue(frame, inst.Word(word));
                value.insert(value.end(), member.begin(), member.end());
            }
            frame.values[inst.ResultId()] = value.size() == GetScalarCount(inst.TypeId()) ? value : UnknownValue(inst.TypeId());
        } break;

        case spv::OpCompositeExtract: {
            uint32_t type_id = GetTypeOf(frame, inst.Word(3));
            const Value composite = GetValue(frame, inst.Word(3));
            Value value = UnknownValue(inst.TypeId());
            if (type_id != 0 && composite.size() == GetScalarCount(type_id)) {
                const uint32_t first = GetScalarIndex(type_id, inst, 4);
                std::copy_n(composite.begin() + first, value.size(), value.begin());
            }
            frame.values[inst.ResultId()] = value;
        } break;

        case spv::OpCompositeInsert: {
            uint32_t type_id = inst.TypeId();
            Value value = GetValue(frame, inst.Word(4));
            if (value.size() == GetScalarCount(type_id)) {
                const Value object = GetValue(frame, inst.Word(3));
                const uint32_t first = GetScalarIndex(type_id, inst, 5);
                for (uint32_t i = 0; i < GetScalarCount(type_id); ++i) {
                    value[first + i] = i < object.size() ? object[i] : BufferAccessProgramBuilder::Unknown();
                }
            } else {
                value = UnknownValue(type_id);
            }
            frame.values[inst.ResultId()] = value;
        } break;

        case spv::OpVectorShuffle: {
            Value vectors = GetValue(frame, inst.Word(3));
            const Value second_vector = GetValue(frame, inst.Word(4));
            const uint32_t first_vector_size = GetScalarCount(GetTypeOf(frame, inst.Word(3)));
            vectors.resize(first_vector_size, BufferAccessProgramBuilder::Unknown());
            vectors.insert(vectors.end(), second_vector.begin(), second_vector.end());
            Value value = UnknownValue(inst.TypeId());
            for (uint32_t i = 0; i < value.size(); ++i) {
                const uint32_t component = inst.Word(5 + i);
                if (component < vectors.size()) {
                    value[i] = vectors[component];
                }
            }
            frame.values[inst.ResultId()] = value;
        } break;

        case spv::OpVectorExtractDynamic: {
            const Value vector = GetValue(frame, inst.Word(3));
            const Operand index = GetIndex(frame, inst.Word(4));
            Operand component = vector[0];
            for (uint32_t i = 1; i < vector.size(); ++i) {
                const Operand is_component = builder_.Emit(kBufferAccessOp_IEqual, index, BufferAccessProgramBuilder::Immediate(i));
                component = builder_.Emit(kBufferAccessOp_Select, is_component, vector[i], component);
            }
            frame.values[inst.ResultId()] = {component};
        } break;

        case spv::OpBitFieldUExtract:
        case spv::OpBitFieldSExtract: {
            Value& value = frame.values[inst.ResultId()];
            value = UnknownValue(inst.TypeId());
            const Value base = GetValue(frame, inst.Word(3));
            const uint32_t program_opcode =
                opcode == spv::OpBitFieldUExtract ? kBufferAccessOp_BitFieldUExtract : kBufferAccessOp_BitFieldSExtract;
            for (uint32_t i = 0; i < value.size() && i < base.size() && Is32Bit(inst.TypeId()); ++i) {
                value[i] = builder_.Emit(program_opcode, base[i], GetIndex(frame, inst.Word(4)), GetIndex(frame, inst.Word(5)));
            }
        } break;

        // CLAUDE_COMMENT clang-format off
        case spv::OpNot:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_Not);
            break;
        case spv::OpBitCount:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_BitCount);
            break;
        case spv::OpBitReverse:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_BitReverse);
            break;
        case spv::OpFNegate:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_FNegate);
            break;
        case spv::OpConvertFToU:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_FToU);
            break;
        case spv::OpConvertFToS:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_FToS);
            break;
        case spv::OpConvertSToF:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_SToF);
            break;
        case spv::OpConvertUToF:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_UToF);
            break;
        // CLAUDE_COMMENT Second operand is an implicit 0
        case spv::OpLogicalNot:
            frame.values[inst.ResultId()] = unary(kBufferAccessOp_IEqual);
            break;
            // CLAUDE_COMMENT clang-format on

        case spv::OpSNegate: {
            Value& value = frame.values[inst.ResultId()];
            value = UnknownValue(inst.TypeId());
            const Value operand = GetValue(frame, inst.Word(3));
            for (uint32_t i = 0; i < value.size() && i < operand.size() && Is32Bit(inst.TypeId()); ++i) {
                value[i] = builder_.Emit(kBufferAccessOp_ISub, BufferAccessProgramBuilder::Immediate(0), operand[i]);
            }
        } break;

        case spv::OpExtInst:
            frame.values[inst.ResultId()] = AddExtInst(frame, inst);
            break;

        default: {
            if (AtomicOperation(opcode)) {
                const Pointer pointer = GetPointer(frame, inst.Word(inst.ResultId() == 0 ? 1 : 3));
                uint32_t type_id = inst.TypeId();
                if (opcode == spv::OpAtomicStore) {
                    type_id = GetTypeOf(frame, inst.Word(4));
                }
                if (pointer.kind == Pointer::Buffer) {
                    Check(pointer, type_id != 0 ? type_id : pointer.type_id, inst);
                    builder_.MarkAtomic(pointer.buffer);
                }
                if (inst.ResultId() != 0) {
                    frame.values[inst.ResultId()] = UnknownValue(inst.TypeId());
                }
            } else if (inst.ResultId() != 0 && inst.TypeId() != 0) {
                // CLAUDE_COMMENT AddBinary() returns an unknown value if it does not handle the instruction
                const bool has_two_operands = inst.Length() == 5;
                frame.values[inst.ResultId()] = has_two_operands
                                                    ? AddBinary(inst, GetValue(frame, inst.Word(3)), GetValue(frame, inst.Word(4)))
                                                    : UnknownValue(inst.TypeId());
            }
        } break;
    }
}

}  // namespace spirv
}  // namespace gpuav
