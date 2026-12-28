set(TARGET llamango-heretic)

add_executable(${TARGET}
    main.cpp
    prompt-files.cpp
    capture.cpp
    methods.cpp
    ../qlora/adapter.cpp
    ../qlora/adapter-save.cpp
    methods-gpu.cpp
)

target_include_directories(${TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../qlora
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/vendor
)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

add_dependencies(llamango ${TARGET})
install(TARGETS ${TARGET} RUNTIME)
