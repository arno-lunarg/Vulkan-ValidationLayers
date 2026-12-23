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

#include "gpuav/validation_cmd/gpuav_buffer_access.h"

#include "generated/gpuav_offline_spirv.h"
#include "gpuav/core/gpuav.h"
#include "gpuav/core/gpuav_validation_pipeline.h"
#include "gpuav/instrumentation/descriptor_checks_classic.h"
#include "gpuav/resources/gpuav_shader_resources.h"
#include "gpuav/resources/gpuav_state_trackers.h"
#include "gpuav/shaders/gpuav_error_buffer.h"
#include "gpuav/shaders/validation_cmd/buffer_access.h"
#include "gpuav/spirv/buffer_access_program.h"
#include "state_tracker/last_bound_state.h"
#include "utils/vk_api_utils.h"

namespace gpuav {
namespace valcmd {

// CLAUDE_COMMENT buffer_access.comp accesses the error buffer through its address, and needs to know its layout
static_assert(offsetof(shader::ErrorBuffer, error_buffer_written_count) ==
              shader::kBufferAccess_ErrorBufferWrittenCount * sizeof(uint32_t));
static_assert(offsetof(shader::ErrorBuffer, runtime_array_) == shader::kBufferAccess_ErrorBufferRecords * sizeof(uint32_t));
static_assert(sizeof(shader::ErrorRecord) == shader::kBufferAccess_ErrorRecordDwords * sizeof(uint32_t));

using ProgramPtr = std::shared_ptr<const spirv::BufferAccessProgram>;

// CLAUDE_COMMENT Arbitrary limits
// ---
// One validation thread per shader invocation, when all of them do not access the same offsets
static constexpr uint32_t kMaxThreadsPerCommand = 1u << 20;
// CLAUDE_COMMENT Number of invocations is not known on the CPU
static constexpr uint32_t kThreadsPerIndirectCommand = 4096;
static constexpr uint32_t kMaxIndirectDraws = 1024;
// CLAUDE_COMMENT Smallest maxComputeWorkGroupCount allowed by the spec
static constexpr uint32_t kMaxThreads = 65535 * shader::kBufferAccess_LocalSize;
// CLAUDE_COMMENT Shared by all threads of a dispatch, so that it ends long before the OS thinks the GPU hangs (2s on Windows).
// Example: 1 million threads can run 256 instructions each, a single one can run kBufferAccess_MaxSteps
static constexpr uint32_t kMaxTotalSteps = 1u << 26;
static constexpr uint32_t kMinStepsPerThread = 256;

struct BufferAccessShader {
    static size_t GetSpirvSize() { return validation_cmd_buffer_access_comp_size * sizeof(uint32_t); }
    static const uint32_t* GetSpirv() { return validation_cmd_buffer_access_comp; }

    shader::BufferAccessPushData push_constants{};

    static std::vector<VkDescriptorSetLayoutBinding> GetDescriptorSetLayoutBindings() { return {}; }

    std::vector<VkWriteDescriptorSet> GetDescriptorWrites() const { return {}; }
};

struct BufferAccessCbState {
    BufferAccessCbState(Validator& gpuav, CommandBufferSubState& cb_state) {
        command_gates = cb_state.gpu_resources_manager.GetArrayBufferRange<shader::BufferAccessDwords>(
            vko::BufferCacheType::HostCoherent, gpuav.gpuav_settings.indices_buffer_count);
        command_gates.Clear();
    }

    // CLAUDE_COMMENT One per error logger. Not 0 if command must not run
    vko::BufferRange<shader::BufferAccessDwords> command_gates;
    // CLAUDE_COMMENT Conditional rendering was started for the current command
    bool is_command_gated = false;

    // CLAUDE_COMMENT Programs already copied to the GPU
    vvl::unordered_map<ProgramPtr, vko::GpuPointer<shader::BufferAccessCode>> programs;

    // CLAUDE_COMMENT Current render pass, header is not valid if it started in another command buffer
    vko::BufferRange<shader::BufferAccessHeader> render_pass_header;
    std::vector<shader::BufferAccessJob> render_pass_jobs;
    bool is_render_pass_suspending = false;
};

void RegisterBufferAccessValidation(Validator& gpuav, CommandBufferSubState& cb_state) {
    if (!gpuav.gpuav_settings.shader_instrumentation.descriptor_checks) {
        return;
    }

    // CLAUDE_COMMENT Command buffer can be submitted again
    cb_state.on_cb_completion_functions.emplace_back([](Validator&, CommandBufferSubState& cb_state, QueueSubmission&,
                                                        CommandBufferSubmitInfo&, const vvl::CommandBufferSubmitInfo&,
                                                        const Location&) {
        if (const auto* state = cb_state.shared_resources_cache.TryGet<BufferAccessCbState>()) {
            state->command_gates.Clear();
        }
        return true;
    });
}

ActionCommandInfo IndirectCommand(const Validator& gpuav, ActionCommandType type, VkBuffer buffer, VkDeviceSize offset,
                                  uint32_t draw_count, uint32_t stride, VkBuffer count_buffer, VkDeviceSize count_offset) {
    auto get_address = [&gpuav](VkBuffer handle, VkDeviceSize byte_offset) -> VkDeviceAddress {
        const auto buffer_state = gpuav.Get<vvl::Buffer>(handle);
        const VkDeviceAddress address = buffer_state ? SubState(*buffer_state).GetDeviceAddress() : 0;
        return address != 0 ? address + byte_offset : 0;
    };

    ActionCommandInfo command;
    command.type = type;
    command.indirect_address = get_address(buffer, offset);
    command.stride = stride;
    command.draw_count = std::min(draw_count, kMaxIndirectDraws);
    if (count_buffer != VK_NULL_HANDLE) {
        command.count_address = get_address(count_buffer, count_offset);
    }

    // CLAUDE_COMMENT Shader can't read the parameters
    if (command.indirect_address == 0 || (count_buffer != VK_NULL_HANDLE && command.count_address == 0)) {
        command.draw_count = 0;
    }
    return command;
}

// CLAUDE_COMMENT Handled as if it was an indirect draw
template <typename IndirectCommandType, typename GetDraw>
static ActionCommandInfo CreateMultiDrawCommand(CommandBufferSubState& cb_state, ActionCommandType type, uint32_t draw_count,
                                                GetDraw&& get_draw) {
    ActionCommandInfo command;
    command.type = type;
    command.stride = sizeof(IndirectCommandType);
    command.draw_count = std::min(draw_count, kMaxIndirectDraws);
    if (command.draw_count != 0) {
        const auto draws = cb_state.gpu_resources_manager.GetArrayBufferRange<vko::Array<IndirectCommandType>>(
            vko::BufferCacheType::HostCoherent, command.draw_count);
        for (uint32_t i = 0; i < command.draw_count; ++i) {
            draws.mapped_ptr[i] = get_draw(i);
        }
        command.indirect_address = draws.device_address;
    }
    return command;
}

template <typename T>
static const T& GetStridedElement(const T* elements, uint32_t stride, uint32_t i) {
    return *reinterpret_cast<const T*>(reinterpret_cast<const uint8_t*>(elements) + size_t(i) * stride);
}

ActionCommandInfo MultiDrawCommand(CommandBufferSubState& cb_state, uint32_t draw_count, const VkMultiDrawInfoEXT* draws,
                                   uint32_t stride, uint32_t instance_count, uint32_t first_instance) {
    return CreateMultiDrawCommand<VkDrawIndirectCommand>(cb_state, ActionCommandType::Draw, draw_count, [&](uint32_t i) {
        const VkMultiDrawInfoEXT& draw = GetStridedElement(draws, stride, i);
        return VkDrawIndirectCommand{draw.vertexCount, instance_count, draw.firstVertex, first_instance};
    });
}

ActionCommandInfo MultiDrawIndexedCommand(CommandBufferSubState& cb_state, uint32_t draw_count,
                                          const VkMultiDrawIndexedInfoEXT* draws, uint32_t stride, uint32_t instance_count,
                                          uint32_t first_instance, const int32_t* vertex_offset) {
    return CreateMultiDrawCommand<VkDrawIndexedIndirectCommand>(
        cb_state, ActionCommandType::DrawIndexed, draw_count, [&](uint32_t i) {
            const VkMultiDrawIndexedInfoEXT& draw = GetStridedElement(draws, stride, i);
            return VkDrawIndexedIndirectCommand{draw.indexCount, instance_count, draw.firstIndex,
                                                vertex_offset ? *vertex_offset : draw.vertexOffset, first_instance};
        });
}

template <typename Func>
static void ForEachProgram(const LastBound& last_bound, Func&& func) {
    auto for_each_in_status = [&func](const spirv::InstrumentationStatus& status) {
        if (status.host.is_instrumented) {
            for (const ProgramPtr& program : status.host.buffer_access_programs) {
                func(program);
            }
        }
    };

    if (last_bound.pipeline_state) {
        for_each_in_status(SubState(*last_bound.pipeline_state).status);
        return;
    }
    for (uint32_t i = 0; i < kShaderObjectStageCount; ++i) {
        const auto stage = static_cast<ShaderObjectStage>(i);
        if (last_bound.IsValidShaderObjectBound(stage)) {
            if (const vvl::ShaderObject* shader_object_state = last_bound.GetShaderObjectState(stage)) {
                for_each_in_status(SubState(*shader_object_state).instrumented_status);
            }
        }
    }
}

static vko::GpuPointer<shader::BufferAccessCode> GetProgramAddress(CommandBufferSubState& cb_state, BufferAccessCbState& state,
                                                                   const ProgramPtr& program) {
    auto [it, inserted] = state.programs.try_emplace(program);
    if (inserted) {
        const auto code = cb_state.gpu_resources_manager.GetArrayBufferRange<shader::BufferAccessCode>(
            vko::BufferCacheType::HostCoherent, program->code.size());
        memcpy(code.mapped_ptr->instructions(), program->code.data(), program->code.size() * sizeof(program->code[0]));
        it->second = code.DeviceAddress();
    }
    return it->second;
}

static uint32_t GetExecutionModel(VkShaderStageFlagBits stage) {
    switch (stage) {
        case VK_SHADER_STAGE_VERTEX_BIT:
            return shader::kExecutionModel_Vertex;
        case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
            return shader::kExecutionModel_TessellationControl;
        case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
            return shader::kExecutionModel_TessellationEvaluation;
        case VK_SHADER_STAGE_GEOMETRY_BIT:
            return shader::kExecutionModel_Geometry;
        case VK_SHADER_STAGE_FRAGMENT_BIT:
            return shader::kExecutionModel_Fragment;
        case VK_SHADER_STAGE_COMPUTE_BIT:
            return shader::kExecutionModel_GLCompute;
        case VK_SHADER_STAGE_TASK_BIT_EXT:
            return shader::kExecutionModel_TaskEXT;
        case VK_SHADER_STAGE_MESH_BIT_EXT:
            return shader::kExecutionModel_MeshEXT;
        default:
            assert(false);
            return shader::kExecutionModel_Unknown;
    }
}

static uint32_t GetCommandType(ActionCommandType type) {
    switch (type) {
        case ActionCommandType::Draw:
            return shader::kBufferAccessCommand_Draw;
        case ActionCommandType::DrawIndexed:
            return shader::kBufferAccessCommand_DrawIndexed;
        case ActionCommandType::Dispatch:
            return shader::kBufferAccessCommand_Dispatch;
        case ActionCommandType::Unknown:
            break;
    }
    return shader::kBufferAccessCommand_Unknown;
}

// CLAUDE_COMMENT Number of invocations can't always be found from the command, returns std::nullopt if it can
static std::optional<uint32_t> GetFixedInvocationCount(const CommandBufferSubState& cb_state, const LastBound& last_bound,
                                                       VkShaderStageFlagBits stage) {
    switch (stage) {
        case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
        case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
        case VK_SHADER_STAGE_GEOMETRY_BIT:
            return 1;
        case VK_SHADER_STAGE_MESH_BIT_EXT:
            if (last_bound.IsStageBound(VK_SHADER_STAGE_TASK_BIT_EXT)) {
                return 1;
            }
            return std::nullopt;
        case VK_SHADER_STAGE_FRAGMENT_BIT: {
            // CLAUDE_COMMENT This is an estimation, there is no way to know what will be rasterized
            if (last_bound.IsRasterizationDisabled()) {
                return 0;
            }
            // CLAUDE_COMMENT Render area is not known by secondary command buffers
            const VkExtent2D extent = cb_state.base.render_area.extent;
            const uint64_t pixels_count = cb_state.base.IsSecondary() ? vvl::kU64Max : uint64_t(extent.width) * extent.height;
            return uint32_t(std::min<uint64_t>(pixels_count, shader::kMaxErrorsPerCmd));
        }
        default:
            return std::nullopt;
    }
}

static uint32_t GetThreadCount(const ActionCommandInfo& command, const spirv::BufferAccessProgram& program) {
    if (!program.per_invocation) {
        return 1;
    }
    if (command.indirect_address != 0) {
        return kThreadsPerIndirectCommand;
    }

    uint64_t invocations_count = 1;
    auto multiply = [&invocations_count](uint32_t count) {
        invocations_count = std::min<uint64_t>(invocations_count * count, kMaxThreadsPerCommand);
    };
    for (uint32_t i = 0; i < 3; ++i) {
        multiply(command.counts[i]);
        if (command.type == ActionCommandType::Dispatch) {
            multiply(program.local_size[i]);
        }
    }
    return uint32_t(invocations_count);
}

static vko::GpuPointer<shader::BufferAccessDwords> GetPushConstants(CommandBufferSubState& cb_state, VkShaderStageFlagBits stage) {
    constexpr size_t byte_size = shader::kBufferAccess_PushConstantDwords * sizeof(uint32_t);
    const auto range = cb_state.gpu_resources_manager.GetArrayBufferRange<shader::BufferAccessDwords>(
        vko::BufferCacheType::HostCoherent, shader::kBufferAccess_PushConstantDwords);
    range.Clear();
    for (const PushConstantData& chunk : cb_state.push_constant_data_chunks) {
        if ((chunk.stage_flags & stage) != 0 && chunk.offset < byte_size) {
            memcpy(reinterpret_cast<uint8_t*>(range.mapped_ptr->data()) + chunk.offset, chunk.values.data(),
                   std::min(chunk.values.size(), byte_size - chunk.offset));
        }
    }
    return range.DeviceAddress();
}

static vko::GpuPointer<shader::BufferAccessDwords> GetDynamicOffsets(CommandBufferSubState& cb_state, const LastBound& last_bound) {
    // CLAUDE_COMMENT [first dynamic offset of each set][dynamic offsets]
    std::vector<uint32_t> dwords(shader::kDebugInputBindlessMaxDescSets, 0);
    for (uint32_t set_i = 0; set_i < last_bound.ds_slots.size() && set_i < shader::kDebugInputBindlessMaxDescSets; ++set_i) {
        const std::vector<uint32_t>& dynamic_offsets = last_bound.ds_slots[set_i].dynamic_offsets;
        dwords[set_i] = uint32_t(dwords.size());
        dwords.insert(dwords.end(), dynamic_offsets.begin(), dynamic_offsets.end());
    }

    const auto range = cb_state.gpu_resources_manager.GetArrayBufferRange<shader::BufferAccessDwords>(
        vko::BufferCacheType::HostCoherent, dwords.size());
    memcpy(range.mapped_ptr->data(), dwords.data(), dwords.size() * sizeof(uint32_t));
    return range.DeviceAddress();
}

// CLAUDE_COMMENT Fill everything common to all shaders used by the command
static shader::BufferAccessJob GetCommandJob(Validator& gpuav, CommandBufferSubState& cb_state, BufferAccessCbState& state,
                                             const LastBound& last_bound, const ActionCommandInfo& command) {
    auto to_uvec2 = [](VkDeviceAddress address) { return shader::uvec2{uint32_t(address), uint32_t(address >> 32)}; };

    shader::BufferAccessJob job = {};
    job.desc_sets = {GetLastBoundDescSetsAddress(cb_state).ptr};
    job.error_buffer = {cb_state.GetErrorOutputBufferRange().device_address};
    job.cmd_errors_counts = {cb_state.GetCmdErrorsCountsBuffer().Address()};
    job.command_gates = state.command_gates.DeviceAddress();
    job.action_index = cb_state.GetActionCommandIndex(last_bound.bind_point);
    job.error_logger_index = cb_state.GetErrorLoggerIndex();

    job.command = GetCommandType(command.type);
    job.counts = command.counts;
    job.firsts = command.firsts;
    job.draw_count = command.draw_count;
    job.indirect_address = to_uvec2(command.indirect_address);
    job.count_address = to_uvec2(command.count_address);
    job.indirect_stride = command.stride;

    const vvl::IndexBufferBinding& index_buffer = cb_state.base.index_buffer_binding;
    if (command.type == ActionCommandType::DrawIndexed && index_buffer.HasNonNullBuffer()) {
        VkDeviceAddress index_address = index_buffer.Address();
        if (index_address == 0) {
            const auto buffer_state = gpuav.Get<vvl::Buffer>(index_buffer.Buffer());
            index_address = buffer_state ? SubState(*buffer_state).GetDeviceAddress() : 0;
            index_address += index_address != 0 ? index_buffer.BufferOffset() : 0;
        }
        if (index_address != 0) {
            job.index_address = to_uvec2(index_address);
            job.index_byte_size = IndexTypeByteSize(index_buffer.index_type);
            job.index_count = uint32_t(std::min<VkDeviceSize>(index_buffer.size, vvl::kU32Max) / job.index_byte_size);
        }
    }

    job.push_desc_set = shader::kDebugInputBindlessMaxDescSets;
    for (uint32_t set_i = 0; set_i < last_bound.ds_slots.size(); ++set_i) {
        const auto& desc_set = last_bound.ds_slots[set_i].ds_state;
        if (desc_set && desc_set->IsPushDescriptor()) {
            job.push_desc_set = set_i;
            job.push_desc_encodings = SubState(*desc_set).CopyDescriptorEncodings(cb_state);
        }
    }
    return job;
}

// CLAUDE_COMMENT Validation shader runs as soon as the command buffer reaches this command, but what it has to do can be written
// until submission
[[nodiscard]] static bool RecordValidationDispatch(Validator& gpuav, const Location& loc, CommandBufferSubState& cb_state,
                                                   const vko::BufferRange<shader::BufferAccessHeader>& header) {
    auto& pipeline = gpuav.shared_resources_cache.GetOrCreate<valpipe::ComputePipeline<BufferAccessShader>>(gpuav, loc);
    if (!pipeline.Valid()) {
        gpuav.InternalError(cb_state.VkHandle(), loc, "Failed to create BufferAccessShader.");
        return false;
    }

    valpipe::RestorablePipelineState restorable_state(cb_state, VK_PIPELINE_BIND_POINT_COMPUTE);
    if (!pipeline.BindComputePipeline(gpuav, cb_state)) {
        return false;
    }
    BufferAccessShader shader_resources;
    shader_resources.push_constants.header = header.DeviceAddress();
    if (!pipeline.BindShaderResources(gpuav, cb_state, shader_resources)) {
        return false;
    }

    // CLAUDE_COMMENT Wait for what the application wrote in its buffers
    VkMemoryBarrier barrier = vku::InitStructHelper();
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    DispatchCmdPipelineBarrier(cb_state.VkHandle(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                               &barrier, 0, nullptr, 0, nullptr);

    DispatchCmdDispatchIndirect(cb_state.VkHandle(), header.buffer, header.byte_offset);

    // CLAUDE_COMMENT Application commands need to know if they can run
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (gpuav.modified_features.conditionalRendering) {
        barrier.dstAccessMask |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
    }
    DispatchCmdPipelineBarrier(cb_state.VkHandle(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                               &barrier, 0, nullptr, 0, nullptr);
    return true;
}

static void WriteJobs(CommandBufferSubState& cb_state, const vko::BufferRange<shader::BufferAccessHeader>& header,
                      std::vector<shader::BufferAccessJob>& jobs) {
    if (jobs.empty()) {
        return;
    }

    uint32_t total_thread_count = 0;
    for (shader::BufferAccessJob& job : jobs) {
        job.first_thread = total_thread_count;
        job.thread_count = std::min(job.thread_count, kMaxThreads - total_thread_count);
        total_thread_count += job.thread_count;
    }

    const auto jobs_range = cb_state.gpu_resources_manager.GetArrayBufferRange<shader::BufferAccessJobs>(
        vko::BufferCacheType::HostCoherent, jobs.size());
    memcpy(jobs_range.mapped_ptr->jobs(), jobs.data(), jobs.size() * sizeof(shader::BufferAccessJob));

    header.mapped_ptr->dispatch_x = (total_thread_count + shader::kBufferAccess_LocalSize - 1) / shader::kBufferAccess_LocalSize;
    header.mapped_ptr->dispatch_y = 1;
    header.mapped_ptr->dispatch_z = 1;
    header.mapped_ptr->max_steps =
        std::clamp(kMaxTotalSteps / std::max(total_thread_count, 1u), kMinStepsPerThread, shader::kBufferAccess_MaxSteps);
    header.mapped_ptr->job_count = uint32_t(jobs.size());
    header.mapped_ptr->jobs = jobs_range.DeviceAddress();
}

static bool CanRecordValidation(const Validator& gpuav, const CommandBufferSubState& cb_state) {
    return gpuav.gpuav_settings.shader_instrumentation.descriptor_checks && cb_state.base.unprotected &&
           (cb_state.base.GetQueueFlags() & VK_QUEUE_COMPUTE_BIT) != 0;
}

// CLAUDE_COMMENT The validation shader is not affected by conditional rendering, it runs before the render pass
static bool IsConditionalInsideRenderPass(const CommandBufferSubState& cb_state) {
    return cb_state.base.conditional_rendering_active && cb_state.base.conditional_rendering_inside_render_pass;
}

// CLAUDE_COMMENT
// In safe mode, until BufferAccessEndCommand, commands are skipped by the GPU if the validation shader found an error.
// Conditional rendering can't be nested. If the application already uses it, errors are reported but the command is executed.
static void BeginCommandGate(const Validator& gpuav, CommandBufferSubState& cb_state, BufferAccessCbState& state) {
    if (!gpuav.gpuav_settings.safe_mode || !gpuav.modified_features.conditionalRendering ||
        cb_state.base.conditional_rendering_active) {
        return;
    }
    if (cb_state.base.has_inheritance) {
        const auto* inherited_info = vku::FindStructInPNextChain<VkCommandBufferInheritanceConditionalRenderingInfoEXT>(
            cb_state.base.inheritance_info.pNext);
        if (inherited_info && inherited_info->conditionalRenderingEnable) {
            return;
        }
    }

    VkConditionalRenderingBeginInfoEXT begin_info = vku::InitStructHelper();
    begin_info.buffer = state.command_gates.buffer;
    begin_info.offset = state.command_gates.byte_offset + cb_state.GetErrorLoggerIndex() * sizeof(uint32_t);
    // CLAUDE_COMMENT Skip commands if value is *not* 0
    begin_info.flags = VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
    DispatchCmdBeginConditionalRenderingEXT(cb_state.VkHandle(), &begin_info);
    state.is_command_gated = true;
}

void BufferAccessEndCommand(CommandBufferSubState& cb_state) {
    BufferAccessCbState* state = cb_state.shared_resources_cache.TryGet<BufferAccessCbState>();
    if (state && state->is_command_gated) {
        DispatchCmdEndConditionalRenderingEXT(cb_state.VkHandle());
        state->is_command_gated = false;
    }
}

void BufferAccess(Validator& gpuav, const Location& loc, CommandBufferSubState& cb_state, const LastBound& last_bound,
                  const ActionCommandInfo& command) {
    if (!CanRecordValidation(gpuav, cb_state) || IsConditionalInsideRenderPass(cb_state) || command.draw_count == 0) {
        return;
    }
    // CLAUDE_COMMENT Would not be able to report errors
    if (cb_state.GetErrorLoggerIndex() >= gpuav.gpuav_settings.invalid_index_command) {
        return;
    }
    if (last_bound.GetActionDescriptorMode() != vvl::DescriptorModeClassic || GetLastBoundDescSetsAddress(cb_state).ptr == 0) {
        return;
    }

    std::vector<shader::BufferAccessJob> jobs;
    BufferAccessCbState& state = cb_state.shared_resources_cache.GetOrCreate<BufferAccessCbState>(gpuav, cb_state);
    std::optional<shader::BufferAccessJob> command_job;
    ForEachProgram(last_bound, [&](const ProgramPtr& program) {
        const std::optional<uint32_t> fixed_invocation_count = GetFixedInvocationCount(cb_state, last_bound, program->stage);
        const bool are_invocations_known = !fixed_invocation_count && command.type != ActionCommandType::Unknown;
        if (fixed_invocation_count == 0u || (program->per_invocation && !are_invocations_known)) {
            return;
        }

        if (program->uses_push_constants && !command.are_push_constants_known) {
            return;
        }

        if (!command_job) {
            command_job = GetCommandJob(gpuav, cb_state, state, last_bound, command);
        }
        shader::BufferAccessJob& job = jobs.emplace_back(*command_job);
        job.code = GetProgramAddress(cb_state, state, program);
        job.shader_id = program->shader_id;
        job.execution_model = GetExecutionModel(program->stage);
        job.local_size = program->local_size;
        job.per_invocation = program->per_invocation;
        job.fixed_invocation_count = fixed_invocation_count.value_or(0);
        job.thread_count = GetThreadCount(command, *program);
        if (program->uses_push_constants) {
            job.push_constants = GetPushConstants(cb_state, program->stage);
        }
        if (program->uses_dynamic_offsets) {
            job.dynamic_offsets = GetDynamicOffsets(cb_state, last_bound);
        }
    });
    if (jobs.empty()) {
        return;
    }

    if (cb_state.base.active_render_pass) {
        state.render_pass_jobs.insert(state.render_pass_jobs.end(), jobs.begin(), jobs.end());
        BeginCommandGate(gpuav, cb_state, state);
        return;
    }

    const auto header =
        cb_state.gpu_resources_manager.GetBufferRange<shader::BufferAccessHeader>(vko::BufferCacheType::HostCoherent);
    if (RecordValidationDispatch(gpuav, loc, cb_state, header)) {
        WriteJobs(cb_state, header, jobs);
        BeginCommandGate(gpuav, cb_state, state);
    }
}

void BufferAccessBeginRenderPass(Validator& gpuav, const Location& loc, CommandBufferSubState& cb_state,
                                 VkRenderingFlags rendering_flags) {
    if (!CanRecordValidation(gpuav, cb_state)) {
        return;
    }

    BufferAccessCbState& state = cb_state.shared_resources_cache.GetOrCreate<BufferAccessCbState>(gpuav, cb_state);
    state.is_render_pass_suspending = (rendering_flags & VK_RENDERING_SUSPENDING_BIT) != 0;
    // CLAUDE_COMMENT Nothing can be recorded before resuming, but draws can still be added to the dispatch recorded before
    // suspending
    if ((rendering_flags & VK_RENDERING_RESUMING_BIT) != 0) {
        return;
    }

    state.render_pass_jobs.clear();
    state.render_pass_header =
        cb_state.gpu_resources_manager.GetBufferRange<shader::BufferAccessHeader>(vko::BufferCacheType::HostCoherent);
    // CLAUDE_COMMENT Until EndRenderPass, there is nothing to do
    state.render_pass_header.Clear();
    if (!RecordValidationDispatch(gpuav, loc, cb_state, state.render_pass_header)) {
        state.render_pass_header = {};
    }
}

void BufferAccessEndRenderPass(CommandBufferSubState& cb_state) {
    BufferAccessCbState* state = cb_state.shared_resources_cache.TryGet<BufferAccessCbState>();
    if (!state) {
        return;
    }

    if (state->render_pass_header.Valid()) {
        WriteJobs(cb_state, state->render_pass_header, state->render_pass_jobs);
    }
    if (!state->is_render_pass_suspending) {
        state->render_pass_header = {};
        state->render_pass_jobs.clear();
    }
}

// CLAUDE_COMMENT Draws in a secondary command buffer can be inside a render pass started by the primary, so it is the one
// validating them
void BufferAccessExecuteCommands(CommandBufferSubState& cb_state, CommandBufferSubState& secondary_cb_state) {
    const BufferAccessCbState* secondary_state = secondary_cb_state.shared_resources_cache.TryGet<BufferAccessCbState>();
    if (!secondary_state || secondary_state->render_pass_jobs.empty() || IsConditionalInsideRenderPass(cb_state)) {
        return;
    }

    BufferAccessCbState& state = cb_state.shared_resources_cache.GetOrCreate<BufferAccessCbState>(cb_state.gpuav_, cb_state);
    state.render_pass_jobs.insert(state.render_pass_jobs.end(), secondary_state->render_pass_jobs.begin(),
                                  secondary_state->render_pass_jobs.end());
}

}  // namespace valcmd
}  // namespace gpuav
