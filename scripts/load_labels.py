import pandas as pd
from pathlib import Path

# Get the project root (parent of scripts folder)
PROJECT_ROOT = Path(__file__).parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "lego_part_categories_big.csv"

df = pd.read_csv(CSV_PATH)

# Make mapping dictionaries
label_by_id = dict(zip(df["ID"].astype(str), df["my_label"]))
bigcat_by_id = dict(zip(df["ID"].astype(str), df["bigcat"]))
subcat_by_id = dict(zip(df["ID"].astype(str), df["subcat"]))

print("Total unique parts:", len(label_by_id))
print("Example lookup ->", "10126:", bigcat_by_id["10126"])
