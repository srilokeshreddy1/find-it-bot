# 01 · Environment setup

How the Find-It Bot development machine was set up, in order, with the versions that were installed and the problems hit along the way. Follow it top to bottom to rebuild the environment on a fresh Ubuntu 24.04 machine.

## Target machine

| Item | Value |
|---|---|
| Laptop | Lenovo Legion Pro 7 16AFR10H |
| CPU | AMD Ryzen 9 9955HX3D (16 cores / 32 threads) |
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU, 16 GB VRAM (sm_120) |
| RAM | 64 GB (62 GiB usable) + 8 GB swap |
| Disk | 541 GB root partition (~490 GB free at start) |
| OS | Ubuntu 24.04.5 LTS (noble), kernel 7.0 |

## Installed stack (summary)

| Layer | Component | Version |
|---|---|---|
| Driver | NVIDIA driver | 595.99.02 (CUDA 13.2 capable) |
| Middleware | ROS 2 | Jazzy |
| ROS packages | Nav2, slam_toolbox, RTAB-Map, ros_gz, Foxglove bridge, teleop_twist_keyboard | apt (`ros-jazzy-*`) |
| Backup sim | Gazebo Harmonic | Gazebo Sim 8.15 |
| Main sim | Isaac Sim | 6.2.0 (pip) |
| RL | Isaac Lab | 3.0.0 (source, `release/3.0.0`) |
| Containers | Docker / NVIDIA Container Toolkit | 29.9.3 / 1.20.2 |
| Python tooling | uv | 0.13.8 |
| LLM runtime | Ollama | 0.40.16 |
| Editor | VS Code | apt (Microsoft repo) |
| Base tools | git / Python / cmake / gcc | 2.43 / 3.12.3 / 3.28.3 / 13.3 |

## Folder layout

```
~/find-it-bot/                     # project repo (github.com/srilokeshreddy1/find-it-bot)
  .venv-perception/                # perception Python env (not committed)
~/isaac/
  env_isaaclab/                    # Isaac Sim + Isaac Lab Python env
  IsaacLab/                        # Isaac Lab source checkout
~/IsaacSim-ros_workspaces/jazzy_ws # Isaac Sim ROS 2 sample packages (carter_navigation, ...)
```

Three separate Python environments are used on purpose (perception, Isaac, and later Habitat). They need different PyTorch/CUDA builds and must not break each other.

---

## 1. Check what is already installed

```bash
lsb_release -a                 # Ubuntu 24.04
free -h; df -h ~               # RAM, disk
nvidia-smi                     # driver, GPU, "CUDA Version" must be >= 12.8
git --version; python3 --version; cmake --version; gcc --version
ls /opt/ros/                   # ROS 2 distros present
```

At the start, the driver, base tools and ROS 2 Jazzy (with colcon, rosdep and RViz2) were already present. Everything else below was installed.

> Don't run `sudo apt install nvidia-cuda-toolkit` even though Ubuntu suggests it when `nvcc` is missing. It installs an old CUDA that can conflict with the driver. PyTorch wheels ship their own CUDA runtime, so `nvcc` isn't needed.

## 2. ROS 2 packages and Gazebo Harmonic

```bash
echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
source ~/.bashrc
sudo apt update
sudo apt install -y ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
  ros-jazzy-slam-toolbox ros-jazzy-rtabmap-ros \
  ros-jazzy-ros-gz ros-jazzy-foxglove-bridge \
  ros-jazzy-teleop-twist-keyboard
```

`ros-jazzy-ros-gz` pulls in Gazebo Harmonic.

**Check:**
```bash
ros2 pkg prefix nav2_bringup rtabmap_ros slam_toolbox ros_gz_bridge foxglove_bridge
gz sim --version
```

## 3. uv

Use the official installer, not the snap:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

## 4. Docker (Docker CE from Docker's repo)

Don't use the snap or `docker.io`, because the snap doesn't work well with the NVIDIA toolkit.

```bash
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
```

The group change only applies after you log out and back in or reboot. Until then, run `newgrp docker` in each terminal where you need it.

**Check:** `groups` lists `docker`, and `docker run hello-world` works without `sudo`.

## 5. NVIDIA Container Toolkit

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**Check:** `docker run --rm --gpus all ubuntu nvidia-smi` shows the RTX 5080 inside the container.

## 6. Ollama

Use the official installer, not the snap:
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

No model has been downloaded yet. The plan uses a 7–8B, 4-bit model that runs on the CPU to keep VRAM free.

## 7. VS Code

```bash
sudo apt install -y wget gpg apt-transport-https
wget -qO- https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor > microsoft.gpg
sudo install -D -o root -g root -m 644 microsoft.gpg /usr/share/keyrings/microsoft.gpg
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/repos/code stable main" | sudo tee /etc/apt/sources.list.d/vscode.list
rm microsoft.gpg
sudo apt update && sudo apt install -y code
```

Extensions:
```bash
for ext in \
  ms-python.python ms-python.vscode-pylance ms-python.debugpy charliermarsh.ruff \
  ms-toolsai.jupyter ms-vscode.cpptools ms-vscode.cmake-tools \
  ranch-hand-robotics.rde-pack \
  ms-azuretools.vscode-docker ms-vscode-remote.remote-containers \
  redhat.vscode-yaml redhat.vscode-xml eamodio.gitlens
do code --install-extension $ext; done
```

The workspace settings in `.vscode/settings.json` point the Python interpreter at `.venv-perception` and add the ROS 2 Jazzy Python paths, so autocomplete finds `rclpy` and the message types.

## 8. Git and GitHub

```bash
git config --global user.name "srilokeshreddy1"
git config --global user.email "349022495+srilokeshreddy1@users.noreply.github.com"
git config --global init.defaultBranch main
```

Commits use GitHub's no-reply address, so no personal email appears in the public history. **Block command line pushes that expose my email** is turned on in GitHub's email settings.

SSH key for pushing:
```bash
ssh-keygen -t ed25519 -C "349022495+srilokeshreddy1@users.noreply.github.com"
cat ~/.ssh/id_ed25519.pub     # add under GitHub → Settings → SSH and GPG keys
ssh -T git@github.com         # "Hi srilokeshreddy1! You've successfully authenticated..."
```

Repo:
```bash
cd ~/find-it-bot
git remote add origin git@github.com:srilokeshreddy1/find-it-bot.git
git push -u origin main
```

> The repo was first created on GitHub as `find-it-BOT`, which made every push print "This repository moved". Renaming it to lowercase `find-it-bot` on GitHub fixed that.

## 9. Perception environment (`.venv-perception`)

```bash
cd ~/find-it-bot
uv venv .venv-perception --python 3.12
source .venv-perception/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install opencv-python open3d open_clip_torch onnxruntime-gpu matplotlib jupyter ipykernel
uv pip freeze > requirements-perception.txt
```

RTX 50-series GPUs need PyTorch built for CUDA 12.8 or newer (`cu128`).

**Checks (passed):**
```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2.11.0+cu128 12.8 True NVIDIA GeForce RTX 5080 Laptop GPU
python -c "import open3d, open_clip, onnxruntime, cv2; print(open3d.__version__, open_clip.__version__, cv2.__version__, onnxruntime.get_device())"
# 0.20.0 4.2.2 5.0.0 GPU
```

SAM 2 and Grounding DINO are installed from their repos on Day 3.

## 10. Isaac Sim 6.2.0 and Isaac Lab 3.0.0 (`~/isaac/env_isaaclab`)

Requirements: Python 3.12, NVIDIA driver 580.65.06 or newer, GLIBC 2.35 or newer (Ubuntu 24.04 has it), 32 GB+ RAM and 16 GB VRAM recommended.

```bash
deactivate 2>/dev/null
mkdir -p ~/isaac && cd ~/isaac
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate
uv pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
uv pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
git clone git@github.com:isaac-sim/IsaacLab.git --branch release/3.0.0
cd IsaacLab
sudo apt install -y cmake build-essential
./isaaclab.sh -i
```

This environment uses the CUDA 13.0 PyTorch build, while the perception environment uses CUDA 12.8. Keeping them separate avoids conflicts.

**Checks (passed):**
```bash
isaacsim          # first launch: accept EULA; window opens; log shows RTX 5080 active and rclpy loaded
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --viz kit
# "Simulation App Startup Complete" ... "[INFO]: Setup complete..." and an empty viewport
```

Notes:
- The first launch compiled shaders for about 50 seconds. Ubuntu showed a "Not responding" dialog during that time. Click **Wait**, never **Force Quit**. To make Ubuntu wait longer before showing it, run `gsettings set org.gnome.mutter check-alive-timeout 60000`.
- `isaaclab.sh is deprecated ... use 'uv run isaaclab'` is only a notice for 3.1. The script works on 3.0.
- The log warnings about hoops libraries, protobuf, an "unknown joystick", the MDL cache and "possible version incompatibility" are harmless.
- `CPU performance profile is set to powersave` slows the simulator. Plug in and switch to the Performance profile: `powerprofilesctl set performance`.
- The Isaac Sim ROS 2 bridge uses the system Jazzy `rclpy` automatically, because `/opt/ros/jazzy` is sourced in `~/.bashrc`. The log shows `Attempting to load system rclpy` → `rclpy loaded`.

## 11. Isaac Sim ROS 2 workspace (`carter_navigation` etc.)

Build this in a terminal with **no Python environment active**, from the workspace root:

```bash
git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
cd ~/IsaacSim-ros_workspaces/jazzy_ws
sudo apt update && sudo apt upgrade -y          # stale apt index caused 404s, see below
sudo rosdep init 2>/dev/null; rosdep update
PIP_BREAK_SYSTEM_PACKAGES=1 rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
echo "source ~/IsaacSim-ros_workspaces/jazzy_ws/install/local_setup.bash" >> ~/.bashrc
```

Result: **33 packages finished, 0 failed.** The stderr warnings (`-Wreorder`, `nodiscard`, `setup.py is deprecated`) are harmless.

**Problem hit:** the first `rosdep install` failed with `404 Not Found` for many `ros-jazzy-*` packages, which left `ros_testing` missing. `topic_based_ros2_control` then failed with `Could not find ... ros_testingConfig.cmake`. The cause was an out-of-date apt index, because the ROS repo had published newer builds. **Fix:** `sudo apt update`, then run rosdep and colcon again. `PIP_BREAK_SYSTEM_PACKAGES=1` is ROS's recommended way to let rosdep install pip dependencies on Python 3.12 or newer.

## Open items

- **Habitat-Sim + Habitat-Lab:** separate conda environment, needed by Day 8.
- **HM3D access:** request it from Matterport early, because approval can take days.
