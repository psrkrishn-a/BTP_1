# BTP_1

## Excluded Large Directories
- `data/`: Excluded from GitHub and local code clones due to size. Obtain or place datasets separately in `data/` before running scripts.
The `data/` directory is excluded from GitHub due to size. Place the dataset files under `data/` using this layout:
Links to Dataset-
QUT-NOISE (`data/QUT-NOISE/`): Link to noise dataset: https://github.com/qutsaivt/QUT-NOISE (download only street, home, car noise)
Raw data (`data/raw/`):Link to voice pathology dataset: https://zenodo.org/records/16874898 (download only  healthy.zip  and  Dysphonie.zip ).


- `venv/`: Excluded from GitHub and local code clones. Recreate the environment using `requirements.txt`:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
