cmake_minimum_required(VERSION 3.20)

option(YEONJOON_BUILD_VCB "Build Vcb analyzers" ON)
option(YEONJOON_BUILD_CALIBRATION_TREE "Build CalibrationTree" ON)
option(YEONJOON_BUILD_HADRON "Build HadronAnalyzer" ON)

if(NOT COMMAND sknano_add_analysis_module)
    message(FATAL_ERROR
        "yeonjoon_Analyzers must be configured through an SKNano build; "
        "set SKNANO_ANALYSIS_MODULE_DIRS to this repository")
endif()

add_subdirectory(CommonInput)

if(YEONJOON_BUILD_VCB)
    add_subdirectory(Vcb)
endif()
if(YEONJOON_BUILD_CALIBRATION_TREE)
    add_subdirectory(CalibrationTree)
endif()
if(YEONJOON_BUILD_HADRON)
    add_subdirectory(Hadron)
endif()

if(BUILD_TESTING)
    add_test(NAME yeonjoon_module_layers
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_layers.sh)
    if(YEONJOON_BUILD_HADRON)
        add_test(NAME hadron_custom_bph_codegen
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/Hadron/tests/test_codegen.py
                         ${CMAKE_CURRENT_SOURCE_DIR}/Hadron/schema/CustomBPHBranches.json
                         ${CMAKE_CURRENT_SOURCE_DIR}/Hadron/scripts/generate_custom_views.py)
    endif()
endif()
