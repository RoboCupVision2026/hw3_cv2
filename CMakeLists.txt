cmake_minimum_required(VERSION 3.10)

project(hw3_cv2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 OpenCV 库
find_package(OpenCV REQUIRED)

# 引入头文件目录
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(include)

# 收集 src 目录下的 C++ 源文件
file(GLOB SOURCES CONFIGURE_DEPENDS src/*.cpp)

# 生成可执行文件
add_executable(hw3_cv2 ${SOURCES})

# 链接 OpenCV 库
target_link_libraries(hw3_cv2 ${OpenCV_LIBS})