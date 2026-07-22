set(Vcb_HEADERS
    include/Vcb/Vcb.h
    include/Vcb/Vcb_DL.h
    include/Vcb/Vcb_FH.h
    include/Vcb/Vcb_SL.h
    include/Vcb/Vcb_SLStudy.h)
set(Vcb_SOURCES
    src/Vcb.cc
    src/Vcb_DL.cc
    src/Vcb_FH.cc
    src/Vcb_SL.cc
    src/Vcb_SLStudy.cc)

sknano_add_analysis_module(
    NAME YeonjoonVcb
    HEADERS ${Vcb_HEADERS}
    SOURCES ${Vcb_SOURCES}
    LINKDEF include/Vcb/LinkDef.hpp
    INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include
    PUBLIC_LIBRARIES YeonjoonCommonInput
    ANALYZERS Vcb Vcb_SL Vcb_DL Vcb_FH Vcb_SLStudy)

install(DIRECTORY data/ DESTINATION share/yeonjoon_Analyzers/Vcb)
