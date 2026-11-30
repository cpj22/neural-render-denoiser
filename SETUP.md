# Setup

1. Install Blender 4.x or 5.x and Python 3.10+.
2. `pip install -r requirements.txt`
3. Generate data: `blender -b -P blender/render_dataset.py -- --out data/raw --num 2000`
4. Pack data: `python blender/extract_passes.py --raw data/raw --out data/npz --preview 8`
5. <!-- training / evaluation / demo commands -->
