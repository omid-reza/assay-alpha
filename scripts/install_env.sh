cd /scratch/omidreza/assay-alpha/src/
python -m pip install -e '../src/third-party/QuantEvolver[backtest,dev]'
cd /scratch/omidreza/assay-alpha/src/third-party/QuantEvolver/
python -m pytest tests -q
