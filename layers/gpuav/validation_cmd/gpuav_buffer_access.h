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

#include <vulkan/vulkan.h>
#include <array>
#include <cstdint>

struct Location;
struct LastBound;

namespace gpuav {
class Validator;
class CommandBufferSubState;

namespace valcmd {

enum class ActionCommandType { Draw, DrawIndexed, Dispatch, Unknown };

// CLAUDE_COMMENT Parameters of a draw/dispatch, used to know which shader invocations it runs
struct ActionCommandInfo {
    // CLAUDE_COMMENT Dispatch: also used for draws starting with a task or mesh shader
    // Unknown: assume shaders run
    ActionCommandType type = ActionCommandType::Unknown;

    // CLAUDE_COMMENT Direct commands
    // Draw: {vertex/index count, instance count, 1}. Dispatch: group count
    std::array<uint32_t, 3> counts = {1, 1, 1};
    // CLAUDE_COMMENT Draw: {first vertex/index, first instance, vertex offset}. Dispatch: base group
    std::array<uint32_t, 3> firsts = {0, 0, 0};

    // CLAUDE_COMMENT Indirect commands
    VkDeviceAddress indirect_address = 0;
    VkDeviceAddress count_address = 0;
    uint32_t stride = 0;

    // CLAUDE_COMMENT If 0, nothing is validated
    uint32_t draw_count = 1;

    // CLAUDE_COMMENT False if the GPU can overwrite them. Example: generated commands
    bool are_push_constants_known = true;
};

ActionCommandInfo IndirectCommand(const Validator& gpuav, ActionCommandType type, VkBuffer buffer, VkDeviceSize offset,
                                  uint32_t draw_count, uint32_t stride, VkBuffer count_buffer = VK_NULL_HANDLE,
                                  VkDeviceSize count_offset = 0);
ActionCommandInfo MultiDrawCommand(CommandBufferSubState& cb_state, uint32_t draw_count, const VkMultiDrawInfoEXT* draws,
                                   uint32_t stride, uint32_t instance_count, uint32_t first_instance);
ActionCommandInfo MultiDrawIndexedCommand(CommandBufferSubState& cb_state, uint32_t draw_count,
                                          const VkMultiDrawIndexedInfoEXT* draws, uint32_t stride, uint32_t instance_count,
                                          uint32_t first_instance, const int32_t* vertex_offset);

// CLAUDE_COMMENT
// Validates offsets of UBO/SSBO accesses, using a compute shader running *before* the application command.
// By default errors are only reported. In safe mode commands are wrapped in conditional rendering, so the GPU skips them when an
// error is found.
//
// Nothing can be dispatched inside a render pass, so for draws:
// - BeginRenderPass records an indirect dispatch
// - EndRenderPass, now that all draws are known, writes its parameters
void RegisterBufferAccessValidation(Validator& gpuav, CommandBufferSubState& cb_state);
void BufferAccess(Validator& gpuav, const Location& loc, CommandBufferSubState& cb_state, const LastBound& last_bound,
                  const ActionCommandInfo& command);
void BufferAccessEndCommand(CommandBufferSubState& cb_state);
void BufferAccessBeginRenderPass(Validator& gpuav, const Location& loc, CommandBufferSubState& cb_state,
                                 VkRenderingFlags rendering_flags);
void BufferAccessEndRenderPass(CommandBufferSubState& cb_state);
void BufferAccessExecuteCommands(CommandBufferSubState& cb_state, CommandBufferSubState& secondary_cb_state);

}  // namespace valcmd
}  // namespace gpuav
