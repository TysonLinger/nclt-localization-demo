# Multi-stage Dockerfile for the NCLT localization demo.
#
# Stage 1 (tools): Pure-Python nclt_tools package + bag conversion.
#   No ROS2 runtime needed — uses the rosbags library.
#
# Stage 2 (ros): Full ROS2 Humble image for running the EKF pipeline.
#   Includes robot_localization, rosbag2, tf2, and all ROS2 packages.
#
# Usage:
#   # Convert NCLT data to ROS2 bag (no ROS2 runtime needed):
#   docker compose run --rm tools
#
#   # Run the full EKF localization pipeline:
#   docker compose run --rm ros ros2 launch nclt_localization replay.launch.py

# ── Stage 1: tools (bag converter) ─────────────────────────────────────────
FROM python:3.11-slim AS tools

WORKDIR /workspace

# Install Python dependencies
RUN pip install --no-cache-dir numpy rosbags

# Copy and install nclt_tools
COPY src/nclt_tools /workspace/src/nclt_tools
RUN pip install --no-cache-dir /workspace/src/nclt_tools

# Default command: print usage
CMD ["python", "-m", "nclt_tools.bag_converter", "--help"]


# ── Stage 2: ros (EKF + bag playback) ─────────────────────────────────────
FROM ros:humble-ros-base AS ros

# Install ROS2 packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-robot-localization \
    ros-humble-rosbag2 \
    ros-humble-rosbag2-storage-default-plugins \
    ros-humble-tf2-ros \
    ros-humble-tf2-tools \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (rosbags needed in ROS image too for bag info)
RUN pip3 install --no-cache-dir numpy rosbags matplotlib

WORKDIR /workspace

# Copy nclt_tools and make it importable inside the ROS image. The
# custom_ekf_node imports nclt_tools.ekf2d, so this must actually install.
#
# ros:humble ships apt's pip 22.0.2, which builds this flat-layout PEP 621
# package (pyproject.toml only, no setup.py) into an EMPTY `UNKNOWN-0.0.0`
# wheel — it ignores [project] and nothing named nclt_tools gets installed.
# Upgrading pip first (the tools stage's newer pip installs it correctly)
# fixes the wheel build. PYTHONPATH is a belt-and-suspenders guarantee that
# the copied source is importable regardless of the wheel build; the runtime
# entrypoint sources ROS setup.bash, which prepends to (does not clobber) it.
COPY src/nclt_tools /workspace/src/nclt_tools
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir /workspace/src/nclt_tools
ENV PYTHONPATH=/workspace/src/nclt_tools

# Copy and build the ROS2 nclt_localization package
COPY src/nclt_localization /workspace/src/nclt_localization
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && \
    cd /workspace && \
    colcon build --symlink-install \
        --packages-select nclt_localization \
        --cmake-args -DCMAKE_BUILD_TYPE=Release 2>&1"

# Update the ROS2 entrypoint to also source the colcon overlay
RUN printf '#!/bin/bash\nset -e\nsource /opt/ros/humble/setup.bash\n[ -f /workspace/install/setup.bash ] && source /workspace/install/setup.bash\nexec "$@"\n' \
    > /ros_entrypoint.sh && chmod +x /ros_entrypoint.sh

# Source both ROS2 and the colcon workspace on interactive login
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc && \
    echo "[ -f /workspace/install/setup.bash ] && source /workspace/install/setup.bash" >> ~/.bashrc

# Default: drop into bash (entrypoint handles sourcing)
CMD ["/bin/bash"]
