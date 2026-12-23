// Copyright (c) 2026 The Khronos Group Inc.
// Copyright (c) 2026 Valve Corporation
// Copyright (c) 2026 LunarG, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef GPU_SHADERS_BUFFER_ACCESS_H
#define GPU_SHADERS_BUFFER_ACCESS_H

#ifndef __cplusplus
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#endif

#include "gpuav/shaders/gpuav_shader_struct_definition.h"
#include "gpuav/shaders/gpuav_shaders_constants.h"
#include "gpuav/shaders/gpuav_error_header.h"
#include "gpuav/shaders/instrumentation/bound_descriptor_sets.h"

#ifdef __cplusplus
namespace gpuav {
namespace shader {
#endif

// CLAUDE_COMMENT
// An application shader is reduced on the CPU to a "buffer access program": only what is needed to compute the UBO/SSBO offsets it
// accesses. buffer_access.comp interprets those programs, so no pipeline has to be compiled per application shader.
//
// Instructions are uvec4 = {word_0, a, b, c}
//   word_0: | dst register (16 bits) | unused (5 bits) | is a/b/c an immediate (3 bits) | opcode (8 bits) |
//   a/b/c:  register index, or immediate value
//
// Example, "data[index * 4]" with "index" at offset 8 in the push constants, and data[] in set 0 binding 1:
//   r0 = LoadPushConstant 0, 8
//   r0 = IMul r0, 16
//   Check desc_index = 0, offset = r0, last byte = 3 | set = 0, start = 1, count = 1, SPIR-V position
//   End
const uint kBufferAccess_ImmediateShift = 8;
const uint kBufferAccess_DstShift = 16;

const uint kBufferAccess_MaxRegisters = 256;
const uint kBufferAccess_RegisterMask = kBufferAccess_MaxRegisters - 1;
// CLAUDE_COMMENT Arbitrary, prevents hanging on (nearly) infinite loops
const uint kBufferAccess_MaxSteps = 1u << 16;
// CLAUDE_COMMENT One 32-bit scalar each, see kBufferAccessBuiltIn_*
const uint kBufferAccess_BuiltInCount = 18;

const uint kBufferAccessOp_End = 0;
const uint kBufferAccessOp_Jump = 1;              // CLAUDE_COMMENT a: target
const uint kBufferAccessOp_Branch = 2;            // CLAUDE_COMMENT a: condition, b: true target, c: false target
const uint kBufferAccessOp_Mov = 3;               // CLAUDE_COMMENT dst = a
const uint kBufferAccessOp_LoadIndexed = 4;       // CLAUDE_COMMENT dst = registers[b + a], c: array length
const uint kBufferAccessOp_StoreIndexed = 5;      // CLAUDE_COMMENT registers[dst + a] = b, c: array length
const uint kBufferAccessOp_LoadPushConstant = 6;  // CLAUDE_COMMENT dst = push_constants[a + b], in bytes
const uint kBufferAccessOp_LoadBuiltIn = 7;       // CLAUDE_COMMENT dst = built_ins[a]
// CLAUDE_COMMENT Followed by a second uvec4 = {set | flags, first descriptor of the binding, descriptor count, extra}
const uint kBufferAccessOp_LoadBuffer =
    8;  // CLAUDE_COMMENT dst = descriptor[a].data[b + c], extra: first dynamic offset of the binding
const uint kBufferAccessOp_BufferSize = 9;  // CLAUDE_COMMENT dst = size of descriptor[a]
const uint kBufferAccessOp_Check = 10;  // CLAUDE_COMMENT error if (b + c) >= size of descriptor[a], extra: position in the SPIR-V

const uint kBufferAccessOp_IAdd = 16;
const uint kBufferAccessOp_ISub = 17;
const uint kBufferAccessOp_IMul = 18;
const uint kBufferAccessOp_UDiv = 19;
const uint kBufferAccessOp_SDiv = 20;
const uint kBufferAccessOp_UMod = 21;
const uint kBufferAccessOp_SRem = 22;
const uint kBufferAccessOp_SMod = 23;
const uint kBufferAccessOp_ShiftLeft = 24;
const uint kBufferAccessOp_ShiftRight = 25;
const uint kBufferAccessOp_ShiftRightArithmetic = 26;
const uint kBufferAccessOp_And = 27;
const uint kBufferAccessOp_Or = 28;
const uint kBufferAccessOp_Xor = 29;
const uint kBufferAccessOp_Not = 30;
const uint kBufferAccessOp_IEqual = 31;
const uint kBufferAccessOp_INotEqual = 32;
const uint kBufferAccessOp_ULess = 33;
const uint kBufferAccessOp_ULessEqual = 34;
const uint kBufferAccessOp_SLess = 35;
const uint kBufferAccessOp_SLessEqual = 36;
const uint kBufferAccessOp_Select = 37;  // CLAUDE_COMMENT dst = a ? b : c
const uint kBufferAccessOp_UMin = 38;
const uint kBufferAccessOp_UMax = 39;
const uint kBufferAccessOp_SMin = 40;
const uint kBufferAccessOp_SMax = 41;
const uint kBufferAccessOp_SAbs = 42;
const uint kBufferAccessOp_BitFieldUExtract = 43;
const uint kBufferAccessOp_BitFieldSExtract = 44;
const uint kBufferAccessOp_BitCount = 45;
const uint kBufferAccessOp_BitReverse = 46;
const uint kBufferAccessOp_FAdd = 47;
const uint kBufferAccessOp_FSub = 48;
const uint kBufferAccessOp_FMul = 49;
const uint kBufferAccessOp_FDiv = 50;
const uint kBufferAccessOp_FNegate = 51;
const uint kBufferAccessOp_FEqual = 52;
const uint kBufferAccessOp_FLess = 54;
const uint kBufferAccessOp_FLessEqual = 55;
const uint kBufferAccessOp_FToU = 56;
const uint kBufferAccessOp_FToS = 57;
const uint kBufferAccessOp_SToF = 58;
const uint kBufferAccessOp_UToF = 59;
const uint kBufferAccessOp_Floor = 60;
const uint kBufferAccessOp_FMin = 61;
const uint kBufferAccessOp_FMax = 62;

const uint kBufferAccess_SetMask = 0xFF;
const uint kBufferAccess_FlagDynamicOffset = 1u << 8;
// CLAUDE_COMMENT Descriptor count is only known by the descriptor set
const uint kBufferAccess_FlagVariableCount = 1u << 9;

const uint kBufferAccessBuiltIn_VertexIndex = 0;
const uint kBufferAccessBuiltIn_InstanceIndex = 1;
const uint kBufferAccessBuiltIn_BaseVertex = 2;
const uint kBufferAccessBuiltIn_BaseInstance = 3;
const uint kBufferAccessBuiltIn_DrawIndex = 4;
const uint kBufferAccessBuiltIn_GlobalInvocationId = 5;
const uint kBufferAccessBuiltIn_LocalInvocationId = 8;
const uint kBufferAccessBuiltIn_WorkgroupId = 11;
const uint kBufferAccessBuiltIn_LocalInvocationIndex = 14;
const uint kBufferAccessBuiltIn_NumWorkgroups = 15;

const uint kBufferAccessCommand_Draw = 0;
const uint kBufferAccessCommand_DrawIndexed = 1;
// CLAUDE_COMMENT Dispatches, and draws starting with a task or mesh shader
const uint kBufferAccessCommand_Dispatch = 2;
// CLAUDE_COMMENT Parameters are not known, assume the shaders run
const uint kBufferAccessCommand_Unknown = 3;

const uint kBufferAccess_LocalSize = 64;
const uint kBufferAccess_PushConstantDwords = 64;

// CLAUDE_COMMENT Dword offsets into ErrorBuffer
const uint kBufferAccess_ErrorBufferWrittenCount = 1;
const uint kBufferAccess_ErrorBufferRecords = 3;
const uint kBufferAccess_ErrorRecordDwords = 11;

#ifdef __cplusplus
}  // namespace shader
}  // namespace gpuav
#endif

STRUCT_DECLARATION_BEG()

STRUCT_POINTER_BEG(BufferAccessDwords)
STRUCT_RUNTIME_ARRAY(uint, data)
STRUCT_POINTER_END()

STRUCT_POINTER_BEG(BufferAccessCode)
STRUCT_RUNTIME_ARRAY(uvec4, instructions)
STRUCT_POINTER_END()

STRUCT_POINTER_BEG(BufferAccessDescSets)
BoundDescriptorSetsSSBO bound;
STRUCT_POINTER_END()

// CLAUDE_COMMENT One application shader used by one application command
struct BufferAccessJob {
    GPU_POINTER(BufferAccessCode, code);
    GPU_POINTER(BufferAccessDescSets, desc_sets);
    // CLAUDE_COMMENT Push descriptors change while recording, so each command has its own copy
    GPU_POINTER(DescriptorEncodings, push_desc_encodings);
    GPU_POINTER(BufferAccessDwords, push_constants);
    // CLAUDE_COMMENT [first dynamic offset of each set][dynamic offsets]
    GPU_POINTER(BufferAccessDwords, dynamic_offsets);

    // CLAUDE_COMMENT Outputs of the command buffer the command was recorded in
    GPU_POINTER(BufferAccessDwords, error_buffer);
    GPU_POINTER(BufferAccessDwords, cmd_errors_counts);
    GPU_POINTER(BufferAccessDwords, command_gates);

    // CLAUDE_COMMENT Application buffers, only 4 bytes aligned. 0 if not used
    uvec2 indirect_address;
    uvec2 count_address;
    uvec2 index_address;

    uint first_thread;
    uint thread_count;
    // CLAUDE_COMMENT If false, all invocations of the shader do the same accesses: one thread is enough
    uint per_invocation;
    // CLAUDE_COMMENT Number of errors to report when the number of invocations can't be found from the command. Example: fragment
    // shaders
    uint fixed_invocation_count;

    uint command;  // CLAUDE_COMMENT kBufferAccessCommand_*
    uint draw_count;
    uint indirect_stride;
    uint index_byte_size;
    uint index_count;

    // CLAUDE_COMMENT Draw: vertex/index count, instance count. Dispatch: group count
    uvec3 counts;
    // CLAUDE_COMMENT Draw: first vertex/index, first instance, vertex offset. Dispatch: base group
    uvec3 firsts;
    uvec3 local_size;

    uint execution_model;
    uint shader_id;
    uint action_index;
    uint error_logger_index;
    uint push_desc_set;
};
#ifdef __cplusplus
// CLAUDE_COMMENT Must match the GLSL scalar layout
static_assert(sizeof(BufferAccessJob) == 184);
#endif

STRUCT_POINTER_BEG(BufferAccessJobs)
STRUCT_RUNTIME_ARRAY(BufferAccessJob, jobs)
STRUCT_POINTER_END()

STRUCT_POINTER_BEG(BufferAccessHeader)
// CLAUDE_COMMENT Has to be first, used as a VkDispatchIndirectCommand
uint dispatch_x;
uint dispatch_y;
uint dispatch_z;
uint job_count;
GPU_POINTER(BufferAccessJobs, jobs);
// CLAUDE_COMMENT Instructions a thread can run, see kMaxTotalSteps
uint max_steps;
STRUCT_POINTER_END()

struct BufferAccessPushData {
    GPU_POINTER(BufferAccessHeader, header);
};

STRUCT_DECLARATION_END()

#endif
