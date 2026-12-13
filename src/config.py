"""
Central configuration: paths, constants and shared mappings.

Every other module imports from here, so a path or a mapping only has to be
changed in one place.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"
SQL_DIR = ROOT / "sql"

for _d in (PROC_DIR, MODELS_DIR, FIG_DIR, METRICS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Raw files supplied with the project (key -> filename)
RAW_FILES = {
    "transaction": "Transaction.xlsx",
    "user": "User.xlsx",
    "city": "City.xlsx",
    "country": "Country.xlsx",
    "region": "Region.xlsx",
    "continent": "Continent.xlsx",
    "mode": "Mode.xlsx",
    "type": "Type.xlsx",
    "item": "Item.xlsx",
    "updated_item": "Updated_Item.xlsx",
}

# Processed artefacts
MASTER_CSV = PROC_DIR / "master_dataset.csv"
USER_CSV = PROC_DIR / "dim_user.csv"
ATTRACTION_CSV = PROC_DIR / "dim_attraction.csv"
CITY_CSV = PROC_DIR / "dim_city.csv"
CLEANING_LOG_CSV = METRICS_DIR / "cleaning_log.csv"
SQLITE_DB = PROC_DIR / "tourism.db"

# --------------------------------------------------------------------------- #
# Modelling constants
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20          # hold-out share (split by *user*, never by row)
CV_FOLDS = 5

# --------------------------------------------------------------------------- #
# Attraction-type grouping
# The 17 official attraction types are rolled up into 4 broader interest groups.
# The same groups are used to place the generic catalogue categories found in
# Updated_Item.xlsx (Museum / Temple / Market / Beach / Park) on the same scale.
# --------------------------------------------------------------------------- #
TYPE_GROUP = {
    "Beaches": "Beach",
    "National Parks": "Nature & Outdoors",
    "Nature & Wildlife Areas": "Nature & Outdoors",
    "Waterfalls": "Nature & Outdoors",
    "Volcanos": "Nature & Outdoors",
    "Caverns & Caves": "Nature & Outdoors",
    "Ancient Ruins": "Culture & Heritage",
    "Historic Sites": "Culture & Heritage",
    "Religious Sites": "Culture & Heritage",
    "History Museums": "Culture & Heritage",
    "Speciality Museums": "Culture & Heritage",
    "Ballets": "Culture & Heritage",
    "Flea & Street Markets": "Urban & Leisure",
    "Neighborhoods": "Urban & Leisure",
    "Points of Interest & Landmarks": "Urban & Leisure",
    "Spas": "Urban & Leisure",
    "Water Parks": "Urban & Leisure",
}
CATALOGUE_CATEGORY_GROUP = {
    "Museum": "Culture & Heritage",
    "Temple": "Culture & Heritage",
    "Market": "Urban & Leisure",
    "Beach": "Beach",
    "Park": "Nature & Outdoors",
}
TYPE_GROUPS = ["Beach", "Nature & Outdoors", "Culture & Heritage", "Urban & Leisure"]

# The 30 rated attractions sit in three Indonesian destinations. In Item.xlsx their
# AttractionCityId (1, 2, 3) wrongly points at Cameroon/Chad rows of City.xlsx; the
# attraction names and addresses show they belong to Bali, Malang and Yogyakarta.
ITEM_CITY_FIX = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}
ITEM_COUNTRY = "Indonesia"

MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]
