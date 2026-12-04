#!/usr/bin/env bash

if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit 1
fi

echo "Running API tests"

# Make the primal run fast only in the main Python driver, leaving preprocessing solvers unchanged.
find . -type f -name 'runScript.py' -exec sed -i '/"primalMinResTol":/c\    "primalMinResTol": 0.9,' {} \;

# DARhoJSTFoam stops on its rhoJST ANK/NK settings, not on primalMinResTol: add a loose primalMinResTol where
# missing, cap ANK/NK at a few iterations, and turn NK off so the primal runs are short.
for f in DARhoJSTFoam/*/runScript.py; do
  grep -q '"primalMinResTol":' "$f" || sed -i '/"solverName": "DARhoJSTFoam",/a\    "primalMinResTol": 0.9,' "$f"
  sed -i \
    -e 's/"maxIters": [0-9]*,/"maxIters": 5,/' \
    -e 's/"turbDecoupledIters": [0-9]*,/"turbDecoupledIters": 2,/' \
    -e '/"NK": {/,/}/s/"active": True/"active": False/' \
    "$f"
done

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

  (
    cd "$case_dir" || exit 1

    echo "Running preProcessing.sh in ${case_dir#./}"
    ./preProcessing.sh || exit 1

    # Run every discovered Python driver after preprocessing completes.
    for run_script in "${run_scripts[@]}"; do
      script_name=$(basename "$run_script")
      echo "Running ${case_dir#./}/${script_name}"
      python "$script_name" -task=run_model || exit 1
    done
  ) || exit 1
done
