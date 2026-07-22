set(Hadron_HEADERS
    include/Hadron/HadronAnalyzer.h
    include/Hadron/CharmFragmentation.h
    include/Hadron/LambdaCTruthMatcher.h
    include/Hadron/TopJetMatcher.h)
set(Hadron_SOURCES
    src/HadronAnalyzer.cc
    src/CharmFragmentation.cc
    src/LambdaCTruthMatcher.cc
    src/TopJetMatcher.cc)

set(CUSTOM_BPH_SCHEMA ${CMAKE_CURRENT_SOURCE_DIR}/schema/CustomBPHBranches.json)
set(CUSTOM_BPH_GENERATOR ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_custom_views.py)
set(CUSTOM_BPH_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(CUSTOM_BPH_GENERATED_HEADER
    ${CUSTOM_BPH_GENERATED_DIR}/Hadron/CustomBPHInput.h)
add_custom_command(
    OUTPUT ${CUSTOM_BPH_GENERATED_HEADER}
    COMMAND ${Python3_EXECUTABLE} ${CUSTOM_BPH_GENERATOR}
            --schema ${CUSTOM_BPH_SCHEMA}
            --output ${CUSTOM_BPH_GENERATED_HEADER}
    DEPENDS ${CUSTOM_BPH_GENERATOR} ${CUSTOM_BPH_SCHEMA}
    COMMENT "Generating Hadron module CustomBPH views"
    VERBATIM)
add_custom_target(HadronCustomBPHCodegen DEPENDS ${CUSTOM_BPH_GENERATED_HEADER})

sknano_add_analysis_module(
    NAME YeonjoonHadron
    HEADERS ${Hadron_HEADERS}
    SOURCES ${Hadron_SOURCES}
    LINKDEF include/Hadron/LinkDef.hpp
    INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include
    ANALYZERS HadronAnalyzer)
add_dependencies(YeonjoonHadron HadronCustomBPHCodegen)
target_sources(YeonjoonHadron PRIVATE ${CUSTOM_BPH_GENERATED_HEADER})
target_include_directories(YeonjoonHadron PUBLIC
    $<BUILD_INTERFACE:${CUSTOM_BPH_GENERATED_DIR}>)
install(FILES ${CUSTOM_BPH_GENERATED_HEADER} DESTINATION include/Hadron)

install(DIRECTORY schema/ DESTINATION share/yeonjoon_Analyzers/Hadron/schema)
install(DIRECTORY data/ DESTINATION share/yeonjoon_Analyzers/Hadron/data)
