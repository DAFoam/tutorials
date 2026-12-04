#!/usr/bin/env bash

if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit 1
fi

echo "Running API tests"

# Discover case directories that contain both the exact preprocessing script
# and at least one main run script (runScript*.py) in the same folder.
mapfile -d '' case_dirs < <(
  find . -type f -name 'preProcessing.sh' -print0 | while IFS= read -r -d '' preprocessing_script; do
    case_dir=$(dirname "$preprocessing_script")
    if find "$case_dir" -maxdepth 1 -type f -name 'runScript*.py' | grep -q .; then
      printf '%s\0' "$case_dir"
    fi
  done | sort -zu
)

if [ ${#case_dirs[@]} -eq 0 ]; then
  echo "No test cases found."
  exit 0
fi

test_config="$PWD/.github/scripts/configure_api_case.py"
for case_dir in "${case_dirs[@]}"; do
  echo "Discovered case: ${case_dir#./}"

  # Test only the main run script: runScript.py, or every runScript*.py when the case has no runScript.py
  # (e.g. UAV_Propeller). Helper drivers (runPrimal*.py, called by preProcessing.sh) and variants such as
  # runScript_vsp.py are not tested.
  if [ -f "$case_dir/runScript.py" ]; then
    run_scripts=("$case_dir/runScript.py")
  else
    mapfile -t run_scripts < <(find "$case_dir" -maxdepth 1 -type f -name 'runScript*.py' | sort)
  fi

  if [ ${#run_scripts[@]} -eq 0 ]; then
    echo "Skipping ${case_dir#./}: no run scripts found."
    continue
  fi

  # Use disposable inputs so the short solver settings never reach a normal tutorial run.
  scratch=$(mktemp -d) || exit 1
  (
    set -e
    cp -a "$case_dir/." "$scratch/"
    cd "$scratch"
    driver_names=("${run_scripts[@]##*/}")
    python "$test_config" "${driver_names[@]}"

    SECONDS=0
    echo "Running preProcessing.sh in ${case_dir#./}"
    DAFOAM_API_TEST=1 bash -e -o pipefail ./preProcessing.sh
    echo "Preprocessing ${case_dir#./} took ${SECONDS}s"

    task=run_model
    if [[ $case_dir == ./UAV_Propeller ]]; then
      task=runPrimal
    fi
    for script_name in "${driver_names[@]}"; do
      SECONDS=0
      echo "Running ${case_dir#./}/${script_name}"
      python "$script_name" -task="$task"
      echo "${case_dir#./}/${script_name} took ${SECONDS}s"
    done
  )
  status=$?
  if ((status != 0)); then
    echo "Failed in ${case_dir#./}. Case files and logs: $scratch" >&2
    exit "$status"
  fi
  rm -rf -- "$scratch"
done
