add_library(YeonjoonCommonInput INTERFACE)
target_include_directories(YeonjoonCommonInput INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(YeonjoonCommonInput INTERFACE AnalyzerFramework)
install(DIRECTORY include/ DESTINATION include)
