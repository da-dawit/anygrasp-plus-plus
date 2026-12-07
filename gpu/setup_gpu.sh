#!/usr/bin/env bash
# Sets up both grasp detectors (GSNet + graspnet-baseline) on a rented Linux GPU box (tested: Vast.ai PyTorch image,
# Ubuntu 24.04, RTX 3080, driver 580). Idempotent: rerunning skips finished steps.
#
#   bash setup_gpu.sh                 # full build (about 15 min, dominated by the MinkowskiEngine compile)
#   bash setup_gpu.sh /path/wheels    # reuse wheels saved from an earlier build (about 5 min, no compiling)
#
# Pins: Python 3.10, PyTorch 2.1.2+cu118, CUDA 11.8 toolkit, gcc 11, numpy 1.23.5. The image's own CUDA/PyTorch stay
# untouched; everything lives in /root/envs/gn and /opt/cuda-11.8. Wheels target sm_80/86/89 (+PTX): A100/A30,
# RTX 30xx/A-series, RTX 40xx/L4/L40. Detector weights must already be in /root/weights (not redistributable).
#
# Blackwell cards (RTX 50xx, RTX PRO 6000; compute capability 12) can't run those kernels ("no kernel image is
# available"). On them the script uses PyTorch 2.7.1+cu128 and the CUDA 12.8 toolkit and builds for sm_120, with three
# fixes to MinkowskiEngine (below). Tested on an RTX PRO 6000 Blackwell: same grasps as the RTX 4090 build.
set -euxo pipefail
WHEELS_IN=${1:-}
ENV=${ENV:-/root/envs/gn}; PY=$ENV/bin/python; SRC=/root/src; W=${W:-/root/wheels}
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$CAP" -ge 12 ]; then
  CU=/opt/cuda-12.8; ARCH="12.0"; TORCH="torch==2.7.1 torchvision==0.22.1"; TIDX=cu128; NUMPY=1.26.4; CUSPARSE=""
  CUDA_RUN=https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run
else
  CU=/opt/cuda-11.8; ARCH="8.0;8.6;8.9+PTX"; TORCH="torch==2.1.2 torchvision==0.16.2"; TIDX=cu118; NUMPY=1.23.5
  CUSPARSE=nvidia-cusparse-cu11==11.7.5.86
  CUDA_RUN=https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run
fi
export DEBIAN_FRONTEND=noninteractive

# 1. system compilers (CUDA 11.8 supports gcc <= 11; 12.8 does too), BLAS for MinkowskiEngine, parallel downloader
apt-get update -qq && apt-get install -y -qq gcc-11 g++-11 libopenblas-dev aria2 ninja-build

# 2. Python env + PyTorch (the wheel bundles its own CUDA runtime)
source /opt/miniforge3/etc/profile.d/conda.sh
[ -x $PY ] || mamba create -y -q -p $ENV -c conda-forge python=3.10
uv pip install --python $PY $TORCH --index-url https://download.pytorch.org/whl/$TIDX
# nvidia-cusparse-cu11: MinkowskiEngine needs libcusparse.so.11, which the cu118 torch build does not bundle (the cu128
# build brings libcusparse.so.12 itself)
uv pip install --python $PY numpy==$NUMPY ninja setuptools==69.5.1 wheel cython==0.29.37 \
  $CUSPARSE patchelf \
  open3d==0.18.0 scipy==1.10.1 transforms3d==0.4.1 trimesh==4.4.1 tqdm Pillow opencv-python-headless==4.8.1.78 \
  tensorboard h5py dill cvxopt autolab_core matplotlib==3.7.5

# 3. sources at the commits this was tested with
mkdir -p $SRC && cd $SRC
clone() { [ -d "$2" ] || git clone -q "https://github.com/$1.git" "$2"; git -C "$2" checkout -q "$3"; }
clone graspnet/graspnet-baseline       graspnet-baseline    280c215129f759ed8649cb4e89fc5dfee55f4f80
clone graspnet/graspness_unofficial    graspness_unofficial b5abf5aaaf3a797514f89161d8ccc8dfc2ec0eca
clone chenxi-wang/MinkowskiEngine      MinkowskiEngine      1f3ba4e5625eb5aae309008221ab2531e65f184d
clone graspnet/graspnetAPI             graspnetAPI          eb57dd2092d8dbe05312a29c3d0c22f3226efbfc
# graspnetAPI's install_requires pulls autolab-perception and more that inference never imports; install it bare
uv pip install --python $PY --no-deps -e $SRC/graspnetAPI
uv pip install --python $PY --no-build-isolation grasp_nms==1.0.2

if [ -n "$WHEELS_IN" ]; then
  # 4a. reuse compiled wheels (they carry their own CUDA kernels; no toolkit needed at run time)
  uv pip install --python $PY --no-deps --reinstall "$WHEELS_IN"/pointnet2-*.whl "$WHEELS_IN"/knn_pytorch-*.whl \
    "$WHEELS_IN"/MinkowskiEngine-*.whl
else
  # 4b. CUDA toolkit from NVIDIA's runfile (conda kept resolving to 13.x), toolkit only, own directory
  if [ ! -x $CU/bin/nvcc ]; then
    mkdir -p /root/dl && cd /root/dl
    aria2c -q -c -x16 -s16 -k8M --file-allocation=none $CUDA_RUN
    before=$(readlink -e /usr/local/cuda || true)   # empty if the image has no CUDA
    sh $(basename $CUDA_RUN) --silent --toolkit --toolkitpath=$CU --override --no-man-page --tmpdir=/root/dl
    if [ -n "$before" ]; then ln -sfn "$before" /usr/local/cuda; fi   # keep the image's default CUDA
    rm -f $(basename $CUDA_RUN)
  fi
  export CUDA_HOME=$CU PATH=$CU/bin:$PATH CC=gcc-11 CXX=g++-11 TORCH_CUDA_ARCH_LIST="$ARCH" MAX_JOBS=48
  if [ "$CAP" -ge 12 ]; then
    # MinkowskiEngine against CUDA 12.8: (1) thrust headers it used to get for free; (2) CUB now includes NVIDIA's
    # nvtx3, which clashes with the copy MinkowskiEngine bundles; (3) thrust makes cuda::std an associated namespace
    # of the hash map, so libstdc++'s unqualified __to_address in shared_ptr(unique_ptr&&) is ambiguous: build the
    # shared_ptr from the raw pointer and the deleter instead
    cd $SRC/MinkowskiEngine
    add() { grep -q "$2" "$1" || sed -i "0,/^#include/s|^#include|#include $2\n#include|" "$1"; }
    add src/3rdparty/concurrent_unordered_map.cuh "<thrust/execution_policy.h>"
    add src/convolution_kernel.cuh "<thrust/execution_policy.h>"
    add src/coordinate_map_gpu.cu "<thrust/unique.h>"
    add src/coordinate_map_gpu.cu "<thrust/remove.h>"
    add src/spmm.cu "<thrust/execution_policy.h>"
    add src/spmm.cu "<thrust/reduce.h>"
    add src/spmm.cu "<thrust/sort.h>"
    export NVCC_APPEND_FLAGS="-DCCCL_DISABLE_NVTX" CFLAGS="-DCCCL_DISABLE_NVTX"
    $PY - <<'P'
p = "src/coordinate_map_gpu.cuh"
s = open(p).read()
old = """      m_map = map_type::create(
          compute_hash_table_size(size, m_hashtable_occupancy),
          m_unused_element, m_unused_key, m_hasher, m_equal, m_map_allocator);"""
new = """      {
        auto created = map_type::create(
            compute_hash_table_size(size, m_hashtable_occupancy),
            m_unused_element, m_unused_key, m_hasher, m_equal, m_map_allocator);
        auto deleter = created.get_deleter();
        m_map = std::shared_ptr<map_type>(created.release(), deleter);
      }"""
if old in s:
    open(p, "w").write(s.replace(old, new))
P
  fi
  mkdir -p $W
  # pointnet2 and knn from graspnet-baseline serve both detectors: GSNet's pointnet2 copy differs only in line
  # endings and comments, and GSNet's knn (still on the removed THC API) is used only for training labels.
  for d in pointnet2 knn; do
    (cd $SRC/graspnet-baseline/$d && rm -rf build dist ./*.egg-info && $PY setup.py -q bdist_wheel -d $W)
  done
  (cd $SRC/MinkowskiEngine && rm -rf build dist ./*.egg-info && \
    $PY setup.py bdist_wheel -d $W --force_cuda --blas=openblas --cuda_home=$CU)
  # point the backend at NVIDIA's pip copy of libcusparse.so.11 (relative path) and record the dependency
  rm -rf /root/dl/mew && mkdir -p /root/dl/mew/out && cd /root/dl/mew
  $PY -m wheel unpack $W/MinkowskiEngine-0.5.4-cp310-cp310-linux_x86_64.whl -d .
  $ENV/bin/patchelf --set-rpath '$ORIGIN/../nvidia/cusparse/lib' MinkowskiEngine-0.5.4/MinkowskiEngineBackend/_C*.so
  [ -z "$CUSPARSE" ] || sed -i "0,/^Summary/s//Requires-Dist: $CUSPARSE\n&/" \
    MinkowskiEngine-0.5.4/MinkowskiEngine-0.5.4.dist-info/METADATA
  $PY -m wheel pack MinkowskiEngine-0.5.4 -d out && mv out/*.whl $W/
  uv pip install --python $PY --no-deps --reinstall $W/pointnet2-*.whl $W/knn_pytorch-*.whl $W/MinkowskiEngine-*.whl
fi

cd /root && $PY -c "import torch, MinkowskiEngine as ME, pointnet2._ext, knn_pytorch, grasp_nms; \
from graspnetAPI import GraspGroup; print('READY torch', torch.__version__, 'ME', ME.__version__, 'cuda', torch.cuda.is_available())"
