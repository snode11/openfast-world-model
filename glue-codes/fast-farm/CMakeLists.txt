#
# Copyright 2016 National Renewable Energy Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

if (GENERATE_TYPES)
  generate_f90_types(src/FASTWrapper_Registry.txt ${CMAKE_CURRENT_LIST_DIR}/src/FASTWrapper_Types.f90 -noextrap)
  generate_f90_types(src/FAST_Farm_Registry.txt ${CMAKE_CURRENT_LIST_DIR}/src/FAST_Farm_Types.f90 -noextrap)
endif()

add_executable(FAST.Farm
  src/FAST_Farm_WorldModel.f90
  src/FAST_Farm_WorldModel_Wind.f90
  src/FAST_Farm_WorldModel_Aero.f90
  src/FAST_Farm_WorldModel_Blade.f90
  src/FAST_Farm_WorldModel_Loads.f90
  src/FAST_Farm_WorldModel_Physics.f90
  src/FAST_Farm_WorldModel_IO.f90
  src/FAST_Farm_IO.f90
  src/FAST_Farm_IO_Params.f90
  src/FAST_Farm_Subs.f90
  src/FASTWrapper.f90
  src/FAST_Farm.f90
  src/FAST_Farm_Types.f90
  src/FASTWrapper_Types.f90
) 
target_link_libraries(FAST.Farm openfastlib_static wdlib awaelib)
# The blade element loads and the static torsion take most of the time of the physics world model.
set_source_files_properties(
  src/FAST_Farm_WorldModel_Aero.f90
  src/FAST_Farm_WorldModel_Blade.f90
  src/FAST_Farm_WorldModel_Loads.f90
  PROPERTIES COMPILE_OPTIONS "$<$<AND:$<Fortran_COMPILER_ID:GNU>,$<CONFIG:Release>>:-O3>"
)
set_property(TARGET FAST.Farm PROPERTY LINKER_LANGUAGE Fortran)

if (APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$" AND CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  option(FASTFARM_CONSERVATIVE_GNU_ARM64 "Use conservative optimization for native FAST.Farm coupling on Apple silicon" OFF)
  if (FASTFARM_CONSERVATIVE_GNU_ARM64)
    set_property(SOURCE src/FAST_Farm_Types.f90 src/FAST_Farm_Subs.f90 src/FAST_Farm.f90
                 APPEND PROPERTY COMPILE_OPTIONS -O0 -fno-schedule-insns -fno-schedule-insns2)
  endif()
endif()

string(TOUPPER ${CMAKE_Fortran_COMPILER_ID} _compiler_id)
string(TOUPPER ${CMAKE_BUILD_TYPE} _build_type)
if (${_compiler_id} STREQUAL "GNU" AND NOT ${VARIABLE_TRACKING})
  # With variable tracking enabled, the compile step frequently aborts on large modules and
  # restarts with this option off. Disabling avoids this problem when compiling with
  # full optimizations. However, variable tracking should be enabled when actively debugging
  # for better runtime debugging output.
  # https://gcc.gnu.org/onlinedocs/gcc/Debugging-Options.html
  set_source_files_properties(src/FAST_Farm_Types.f90 src/FASTWrapper_Types.f90 src/FASTWrapper.f90 PROPERTIES COMPILE_FLAGS "-fno-var-tracking -fno-var-tracking-assignments")
  set_source_files_properties(src/FAST_Farm_IO.f90 PROPERTIES COMPILE_FLAGS "-fno-var-tracking -fno-var-tracking-assignments")
  set_source_files_properties(src/FAST_Farm_Subs.f90 PROPERTIES COMPILE_FLAGS "-fno-var-tracking -fno-var-tracking-assignments")
  set_source_files_properties(src/FAST_Farm.f90 PROPERTIES COMPILE_FLAGS "-fno-var-tracking -fno-var-tracking-assignments")
elseif (${_compiler_id} MATCHES "^INTEL" AND ${_build_type} STREQUAL "RELEASE" AND NOT WIN32)
  # Compilation hangs on FAST_Farm_Types.f90 with -O3 on linux (on some hardware)
  set_source_files_properties(src/FAST_Farm_Types.f90 PROPERTIES COMPILE_FLAGS "-O2")
endif()

install(TARGETS FAST.Farm
  RUNTIME DESTINATION bin
)
