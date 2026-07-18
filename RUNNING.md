cd Research/MultilingualDynamics/scripts && python preprocess.py


# Normal run — automatically skips completed tasks
python run_capture.py

# Force recompute everything from scratch
python run_capture.py --force


# Run all displacement metrics (skips existing)
python run_analysis.py --displacement --all

# Run all rotation metrics
python run_analysis.py --rotation --all

# Publication-priority metrics and depth-structure validation
python run_analysis.py --displacement
python run_analysis.py --rotation --rotation-magnitude
python run_analysis.py --plot

# Run everything
python run_analysis.py --displacement --all --rotation --all

# Force recompute even if results exist
python run_analysis.py --displacement --all --force
python run_analysis.py --rotation --all --force

# Plot only (no computation)
python run_analysis.py --plot













# 1. Preprocess datasets (one-time)
cd scripts && python preprocess.py && cd ..

# 2. Capture activations + generated text
python run_capture.py

# 3. Compute geometry metrics
python run_analysis.py --displacement --all --rotation --all

# 4. Evaluate task performance
python run_eval.py --all