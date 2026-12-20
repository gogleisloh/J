# 🌋 Vulkan Starter App

## System dependencies

The project builds on GNU/Linux and Windows; macOS is not supported.

The C++ libraries (`glfw`, `vk-bootstrap`, `VulkanMemoryAllocator`, `imgui`, `glm`) are
downloaded automatically by CMake's `FetchContent` during the first configure step, so an
internet connection to GitHub is required once. After that the sources are cached in
`build-*/_deps` and the build works offline.

You still need a compiler, CMake and the Vulkan toolchain installed system-wide.

### Debian / Ubuntu

```bash
sudo apt install build-essential cmake ninja-build git pkg-config \
  libvulkan-dev vulkan-tools vulkan-validationlayers glslc \
  libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxinerama-dev \
  libwayland-dev libxkbcommon-dev wayland-protocols libgl-dev
```

or run the helper script:

```bash
./scripts/install-deps-debian.sh
```

A Vulkan GPU driver is required at runtime and is **not** installed by the script or by
CMake. Install `mesa-vulkan-drivers` for AMD/Intel or the proprietary NVIDIA driver for
your GPU.

`glslc` is required to compile the shaders: without it CMake does not produce the `.spv`
files and the application fails to create the graphics pipeline at startup.

### Windows

Install the [Vulkan SDK](https://vulkan.lunarg.com/) (it provides the loader, headers,
validation layers and `glslc`), Visual Studio 2022 with the C++ workload, and CMake. The
C++ libraries are still fetched by `FetchContent`.

## Getting started

See [System dependencies](#system-dependencies) above for the packages required before you
can build this project.

This project uses C++20 standard and thus requires either of those compilers:
- GCC 10.X
- Clang 10
- Microsoft Visual Studio 2022

This is officially tested on *Windows* and *GNU/Linux platforms*, no *macOS* support yet.
If you have a working macOS solution of this code, consider submitting a PR so others
can build this example code without a hassle!

<ins>**1. Downloading the repository**</ins>

Start by cloning the repository with `git clone --depth 1 https://github.com/vladeemerr/vulkan-starter-app`

This repository does not contain any submodules, it utilizes CMake's `FetchContent` feature instead.

<ins>**2. Configuring the project**</ins>

Run either one of the CMake lines to download dependencies and configure the project:

```bash
cmake --preset debug       # for GNU/Linux (GCC/Clang)
cmake --preset msvc-debug  # for Windows (Visual Studio 2019)
cmake --preset mingw-debug # for Windows (MinGW)
```

If you wish to build in `release` mode, change `debug` to `release`.

If changes are made (added/removed files), or if you want to regenerate project files, rerun the command above.

<ins>**3. Building**</ins>

To build the project, use the line below. You are most likely using `debug` preset, so
the directory that will eventually contain your build files is named `build-debug`.

Likewise for `release` that directory will be named `build-release`

Run one those commands, depending on which preset you chose:

```bash
cmake --build build-debug --parallel # for debug
cmake --build build-release --parallel # for release
```

### Running

`build-*` directory will contain the executable in one of the subdirectories after successful build.

For `msvc-{debug|release}` builds output subdirectory is set to `Debug` or `Release` respectively.
For other configurations output subdirectory is set to `vulkan-starter-app`.

**Make sure your working directory is set to the project root!**
Project root is where this README file resides. Otherwise, the
code responsible for loading shaders or other resources from files will fail,
because relative paths are used.

### Compiling shaders

`CMakeLists.txt` has a build recipe for compiling shader files
along with an application. Look for a comment in this file to see
how to compile your shaders.
