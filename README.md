# BTP_1

#### Excluded Large Directories
- `data/` (~13 GB): Excluded from GitHub and local code clones due to size. Obtain or place datasets separately in `data/` before running scripts.
## Data Directory (`data/` — Excluded, ~13 GB)
The `data/` directory is excluded from GitHub due to size. Place the dataset files under `data/` using this layout:

- `data/manifest.csv` — Dataset manifest mapping audio/sample entries and metadata
- `data/splits.csv` — Train/validation/test split definitions
- `data/raw/` — Raw source recordings/files
- `data/sbvoice/` — SBVoice dataset files
- `data/QUT-NOISE/` — QUT-NOISE background noise dataset files


- `venv/` (~6 GB): Excluded from GitHub and local code clones. Recreate the environment using `requirements.txt`:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
