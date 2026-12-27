# Sourced by every ReCaS job script: go to the repo root and set the environment of a worker node.
cd "${CALWEED_ROOT:-$(dirname "${BASH_SOURCE[0]}")/../../..}"
export HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}   # HTCondor jobs start without HOME
DATA_HOME=${CALWEED_DATA_HOME:-$HOME/CalibratedWeedMapping_data}
export HF_HOME=$DATA_HOME/hf HF_HUB_OFFLINE=1      # weights staged in advance: runs never depend on the Hub
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} PYTHONUNBUFFERED=1
echo "host $(hostname)  start $(date -Is)  code $(cat .code_version 2>/dev/null || git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader || true
