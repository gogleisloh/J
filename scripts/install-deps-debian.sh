#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f /etc/debian_version ]]; then
	echo "This script supports Debian/Ubuntu only." >&2
	exit 1
fi

if [[ "${EUID}" -ne 0 ]]; then
	SUDO="sudo"
else
	SUDO=""
fi

# shellcheck disable=SC2086
${SUDO} apt-get update
# shellcheck disable=SC2086
${SUDO} apt-get install -y \
	build-essential \
	cmake \
	ninja-build \
	git \
	pkg-config \
	libvulkan-dev \
	vulkan-tools \
	vulkan-validationlayers \
	glslc \
	libx11-dev \
	libxrandr-dev \
	libxi-dev \
	libxcursor-dev \
	libxinerama-dev \
	libwayland-dev \
	libxkbcommon-dev \
	wayland-protocols \
	libgl-dev

cat <<'EOF'

System packages installed.

A Vulkan GPU driver is still required at runtime and is not installed by this script:
  - AMD/Intel: sudo apt install mesa-vulkan-drivers
  - NVIDIA:    install the proprietary driver provided by your distribution

Now configure and build the project:
  cmake --preset debug
  cmake --build build-debug --parallel
EOF
