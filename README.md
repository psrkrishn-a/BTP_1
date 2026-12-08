# BTP_1

## Excluded Large Directories
- `data/` (~13 GB): Excluded from GitHub and local code clones due to size. Obtain or place datasets separately in `data/` before running scripts.
- `venv/` (~6 GB): Excluded from GitHub and local code clones. Recreate the environment using `requirements.txt`:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
