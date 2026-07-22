sknano_add_analysis_module(
    NAME YeonjoonCalibrationTree
    HEADERS include/CalibrationTree/CalibrationTree.h
    SOURCES src/CalibrationTree.cc
    LINKDEF include/CalibrationTree/LinkDef.hpp
    INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include
    PUBLIC_LIBRARIES YeonjoonCommonInput
    ANALYZERS CalibrationTree)
