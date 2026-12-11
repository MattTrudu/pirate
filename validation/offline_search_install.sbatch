#!/bin/bash -l
#SBATCH --job-name=offline-search-install
#SBATCH --account=def-jhessels_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus-per-node=h100:1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/project/6004619/mtrudu/offline_search_validation_20261211/install-%j.out
#SBATCH --error=/project/6004619/mtrudu/offline_search_validation_20261211/install-%j.err
set -eo pipefail
source /home/mtrudu/opt/pirate/env-fir.sh
offline_repo=/project/6004619/mtrudu/pirate-offline-search
offline_cpu=/project/6004619/mtrudu/simulator_deps/installed_env/lib/python3.11/site-packages
offline_old=/home/mtrudu/venvs/pirate/lib/python3.11/site-packages
offline_ksgpu=/home/mtrudu/src/ksgpu
offline_job=/project/6004619/mtrudu/offline_search_validation_20261211/installed-${SLURM_JOB_ID}
mkdir -p "$offline_job"
export PYTHONPATH="$offline_repo:$offline_cpu"
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUPY_CACHE_DIR="$SLURM_TMPDIR/cupy" CUDA_CACHE_PATH="$SLURM_TMPDIR/cuda"
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH"
cd "$offline_repo"
python -B -u validation/build_prebuilt_wheel.py --wheel-dir "$offline_job/wheels"
python -m venv --system-site-packages "$offline_job/environment"
"$offline_job/environment/bin/python" -m pip install --no-index --no-deps "$offline_job"/wheels/*.whl
# The existing ksgpu dependency is editable; its .pth hook is not evaluated
# merely by putting the old site-packages directory on PYTHONPATH.
export PYTHONPATH="$offline_job/environment/lib/python3.11/site-packages:$offline_cpu:$offline_old:$offline_ksgpu"
cd "$offline_job"
export OFFLINE_VALIDATION_REPO="$offline_repo" OFFLINE_VALIDATION_JOB="$offline_job"
export OFFLINE_SEARCH_REFERENCE="${OFFLINE_SEARCH_REFERENCE:?Set this to a passing GPU validation directory}"
"$offline_job/environment/bin/run_offline_search" --help
"$offline_job/environment/bin/python" -B -u -m unittest \
    pirate_frb.tests.test_offline_search_input \
    pirate_frb.tests.test_offline_search_merge \
    pirate_frb.tests.test_offline_search_gpu_orchestration \
    pirate_frb.tests.test_offline_producer -v
"$offline_job/environment/bin/python" -B -u - <<'PY'
import os
from pathlib import Path
import runpy
import subprocess
import sys
import json
import pirate_frb

root=Path(os.environ['OFFLINE_VALIDATION_JOB'])
repo=Path(os.environ['OFFLINE_VALIDATION_REPO'])
assert Path(pirate_frb.__file__).is_relative_to(root/'environment')
helpers=runpy.run_path(str(repo/'validation/offline_search_gpu.py'))
fixture=root/'fixture'
fixture.mkdir()
source,dconfig,gconfig,*_=helpers['create_fixture'](fixture)
output=root/'candidates.asdf'
command=[str(root/'environment/bin/run_offline_search'),str(source),
         '--dedispersion-config',str(dconfig),'--grouper-config',str(gconfig),
         '--output',str(output),'--gpus','0']
subprocess.run(command,check=True)
catalog=helpers['read_catalog'](output)
assert len(catalog['events']['event_id'])>0
gold=Path(os.environ['OFFLINE_SEARCH_REFERENCE'])/'streaming.asdf'
helpers['compare_catalogs'](catalog,helpers['read_catalog'](gold))
result=dict(result='PASS',package_path=pirate_frb.__file__,
            installed_console_runs_search=True,comparison_to_source_matches=True,
            events=len(catalog['events']['event_id']),
            native_build='reused unchanged compatible compiled PIRATE binaries')
(root/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY
