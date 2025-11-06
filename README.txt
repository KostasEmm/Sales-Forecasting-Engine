## Installing via `requirements.txt`

If you don’t want a bundled binary, you can install the exact Python dependencies:

```bash
# 1. Clone the repo
git clone https://…/Sales-forecaster.git
cd Sales-forecaster

# 2. Create & activate a virtualenv
python3 -m venv venv
source venv/bin/activate

# 3. Install all dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the GUI  
python frontend/gui.py
