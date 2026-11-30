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

#ifndef GPU_SHADERS_ERROR_BUFFER_H
#define GPU_SHADERS_ERROR_BUFFER_H

#include "gpuav/shaders/gpuav_shader_struct_definition.h"
#include "gpuav/shaders/gpuav_error_header.h"

SHADER_STRUCT_DECLARATIONS_BEG()

struct GpuAvRecordHeader {
    uint shader_error_encoding;
    uint stage_and_instruction_id;
    uint stage_info_0;
    uint stage_info_1;
    uint stage_info_2;
};

struct ErrorRecord {
    GpuAvRecordHeader header;
    uint action_id_error_logger_id;
    uint payload[5];
};

// Instrumentation and validation command shaders bind the error buffer at different places,
// so GLSL includers define GPUAV_ERROR_BUFFER_DESC_SET and GPUAV_ERROR_BUFFER_DESC_BINDING before including this header.
SHADER_STRUCT_BUFFER_BINDING_WITH_UNBOUND_ARRAY_BEG(ErrorBuffer, GPUAV_ERROR_BUFFER_DESC_SET, GPUAV_ERROR_BUFFER_DESC_BINDING)
uint error_records_count;
uint error_buffer_written_count;
SHADER_STRUCT_UNBOUND_ARRAY(ErrorRecord, error_records)
SHADER_STRUCT_BUFFER_BINDING_WITH_UNBOUND_ARRAY_END()

SHADER_STRUCT_DECLARATIONS_END()

#ifdef __cplusplus
namespace gpuav {

[[maybe_unused]] static inline uint32_t GetErrorGroup(const shader::ErrorRecord* error_record) {
    return error_record->header.shader_error_encoding >> shader::kErrorGroup_Shift;
}

[[maybe_unused]] static inline uint32_t GetSubError(const shader::ErrorRecord* error_record) {
    return (error_record->header.shader_error_encoding & shader::kErrorSubCode_Mask) >> shader::kErrorSubCode_Shift;
}

}  // namespace gpuav
#endif

#endif
