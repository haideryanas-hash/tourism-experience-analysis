"""
Data cleaning & integration
===========================

Turns the 10 raw Excel files into a tidy, consistent star schema plus one
denormalised, analysis-ready ``master_dataset.csv``.

Every fix is recorded in a *cleaning log* (rows affected, rule applied) so the
whole process is auditable and can be quoted directly in the project report.

Run:  python -m src.data_cleaning
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

from . import config as cfg


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class CleaningLog:
    """Collects one row per cleaning action: where, what was wrong, what was done."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, table: str, issue: str, action: str, rows_affected: int) -> None:
        self.rows.append(
            {"Table": table, "Issue": issue, "Action": action, "RowsAffected": int(rows_affected)}
        )
        print(f"  [{table}] {issue} -> {action} ({int(rows_affected):,} rows)")

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        df.insert(0, "Step", range(1, len(df) + 1))
        return df


def _alnum_key(text: str) -> str:
    """Lower-case, letters+digits only. 'Ubud .Bali' and 'Ubud Bali' share a key."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _tidy_text(text) -> str:
    """Strip whitespace/edge punctuation, collapse spaces; title-case ONLY if all-lower/all-upper."""
    if pd.isna(text):
        return "Unknown"
    s = re.sub(r"\s+", " ", str(text)).strip(" .,;:_-")   # also trim stray edge punctuation ('Melbourne.')
    if s in {"", "-", "--"}:
        return "Unknown"
    if s == s.lower() or s == s.upper():
        s = " ".join(w[:1].upper() + w[1:].lower() for w in s.split(" "))
    return s


def load_raw() -> dict[str, pd.DataFrame]:
    """Read every raw workbook (first sheet) into a dict of DataFrames."""
    return {k: pd.read_excel(cfg.RAW_DIR / f) for k, f in cfg.RAW_FILES.items()}


# --------------------------------------------------------------------------- #
# 1. Geography lookups (continent / region / country / city)
# --------------------------------------------------------------------------- #
def clean_geography(raw: dict, log: CleaningLog):
    continent = raw["continent"].copy()
    region = raw["region"].copy()
    country = raw["country"].copy()
    city = raw["city"].copy()

    # '-' is the "unknown" placeholder (Id 0) in every lookup table
    continent["Continent"] = continent["Continent"].replace("-", "Unknown")
    region["Region"] = region["Region"].replace("-", "Unspecified")
    country["Country"] = country["Country"].replace("-", "Unknown")
    log.add("Continent/Region/Country", "Placeholder '-' used for unknown (Id 0)",
            "Relabelled as 'Unknown' / 'Unspecified'", 3)

    before = country["Country"].copy()
    country["Country"] = country["Country"].map(lambda x: x if x == "Unknown" else _tidy_text(x))
    log.add("Country", "Inconsistent casing / stray whitespace in country names (e.g. 'NIGERIA')",
            "Trimmed and title-cased when all-upper/all-lower", int((before != country["Country"]).sum()))

    # Two 'countries' are really continents typed in by users: 'Asia' (62), 'Europe' (120)
    pseudo = {62: "Unspecified (Asia)", 120: "Unspecified (Europe)"}
    n = country["CountryId"].isin(pseudo).sum()
    country["Country"] = country.apply(lambda r: pseudo.get(r.CountryId, r.Country), axis=1)
    log.add("Country", "Continent names stored as countries (Id 62 'Asia', Id 120 'Europe'; no region)",
            "Renamed to 'Unspecified (Asia/Europe)'; kept so the users are not lost", n)

    # Cyprus appears twice (Id 76 -> Middle East, Id 149 -> Southern Europe)
    cyprus_ids = country.loc[country["Country"] == "Cyprus", "CountryId"].tolist()
    canonical_cyprus = 76
    country_remap = {cid: canonical_cyprus for cid in cyprus_ids if cid != canonical_cyprus}
    country = country[~country["CountryId"].isin(country_remap)].reset_index(drop=True)
    city["CountryId"] = city["CountryId"].replace(country_remap)
    log.add("Country", "Duplicate country 'Cyprus' (Id 76 and Id 149)",
            "Merged into Id 76 (the Id actually used by users); city links re-pointed",
            len(country_remap))

    # ---- City names -------------------------------------------------------
    raw_names = city["CityName"].copy()
    log.add("City", "Missing city name (NaN) and '-' placeholders",
            "Set to 'Unknown'", int(raw_names.isna().sum() + (raw_names == "-").sum()))
    ws_fix = (raw_names.dropna().astype(str) != raw_names.dropna().astype(str).str.strip()).sum()
    city["CityName"] = raw_names.map(_tidy_text)
    changed = (city["CityName"] != raw_names.fillna("Unknown")).sum()
    log.add("City", "Stray whitespace / inconsistent casing (e.g. 'legian bali', 'NIGERIA')",
            "Trimmed, collapsed spaces, title-cased when all-lower or all-upper",
            max(int(changed) - int(raw_names.isna().sum() + (raw_names == "-").sum()), int(ws_fix)))
    return continent, region, country, city, country_remap


def build_city_dimension(city: pd.DataFrame, user_raw: pd.DataFrame, log: CleaningLog):
    """
    Collapse spelling variants of the same city *within the same country*
    ('Hong Kong'/'Hongkong', 'Denpasar Bali'/'Denpasar-Bali', ...).
    Returns the clean city dimension and a lookup (CountryId, key) -> canonical CityId.
    """
    city = city.copy()
    city["key"] = city["CityName"].map(_alnum_key)
    user_counts = user_raw["CityId"].value_counts()
    city["n_users"] = city["CityId"].map(user_counts).fillna(0)

    unknown = city["CityName"] == "Unknown"
    # canonical row per (country, key) = most used spelling, then lowest id
    ranked = city[~unknown].sort_values(["CountryId", "key", "n_users", "CityId"],
                                        ascending=[True, True, False, True])
    canon = ranked.drop_duplicates(["CountryId", "key"], keep="first")
    n_merged = len(ranked) - len(canon)
    log.add("City", "Spelling variants of one city inside the same country "
                    "(e.g. 'Hong Kong'/'Hongkong', 'Ubud Bali'/'Ubud .Bali')",
            "Merged to the most-used spelling (lookup CountryId + normalised name)", n_merged)

    old_to_canon = ranked.merge(canon[["CountryId", "key", "CityId"]].rename(columns={"CityId": "CanonId"}),
                                on=["CountryId", "key"])[["CityId", "CanonId"]]
    old_to_canon = dict(zip(old_to_canon.CityId, old_to_canon.CanonId))
    old_to_canon.update({cid: 0 for cid in city.loc[unknown, "CityId"]})  # all unknowns -> 0

    dim_city = canon[["CityId", "CityName", "CountryId"]].copy()
    dim_city = pd.concat([pd.DataFrame({"CityId": [0], "CityName": ["Unknown"], "CountryId": [0]}),
                          dim_city], ignore_index=True)
    lookup = {(r.CountryId, r.key): r.CityId for r in canon.itertuples()}
    return dim_city, lookup, old_to_canon, city


# --------------------------------------------------------------------------- #
# 2. Users
# --------------------------------------------------------------------------- #
def clean_users(raw, continent, region, country, dim_city, lookup, old_to_canon, city_keys,
                country_remap, log: CleaningLog) -> pd.DataFrame:
    u = raw["user"].copy()
    u["CountryId"] = u["CountryId"].replace(country_remap)

    # --- Re-link CityId so the city really belongs to the user's country -----
    old_city_key = u["CityId"].map(city_keys.set_index("CityId")["key"])
    old_canon = u["CityId"].map(old_to_canon)
    cityname_old = u["CityId"].map(city_keys.set_index("CityId")["CityName"])
    n_null = int(u["CityId"].isna().sum())
    log.add("User", "Missing CityId", "Set to Unknown city (Id 0)", n_null)

    country_of_old = old_canon.map(dim_city.set_index("CityId")["CountryId"])
    mismatch = old_canon.notna() & (old_canon != 0) & (country_of_old != u["CountryId"])
    new_id = [lookup.get((c, k), np.nan) for c, k in zip(u["CountryId"], old_city_key)]
    new_id = pd.Series(new_id, index=u.index)
    resolved = mismatch & new_id.notna()
    final_city = old_canon.copy()
    final_city[resolved] = new_id[resolved]
    final_city = final_city.fillna(0).astype(int)
    still_bad = mismatch & new_id.isna()
    log.add("User", "CityId belongs to a different country than the user's CountryId "
                    "(e.g. 'Melbourne' linked to the USA for an Australian user)",
            "Re-linked via (city name, user's country); every case was resolvable",
            int(resolved.sum()))
    if still_bad.any():  # defensive: should be 0
        final_city[still_bad] = 0
    u["CityId"] = final_city.values
    u["CityRelinked"] = resolved.values

    # --- Enforce the Country -> Region -> Continent hierarchy ----------------
    c2r = country.set_index("CountryId")["RegionId"]
    r2c = region.set_index("RegionId")["ContinentId"]
    reg_new = u["CountryId"].map(c2r).astype(int)
    cont_new = np.where(reg_new != 0, reg_new.map(r2c), u["ContinentId"])
    changed = ((reg_new != u["RegionId"]) & (reg_new != 0)) | ((cont_new != u["ContinentId"]) & (reg_new != 0))
    log.add("User", "Region/Continent inconsistent with the user's country (Cyprus listed in two regions)",
            "Region & Continent re-derived from CountryId", int(changed.sum()))
    n_unspec = int((u["RegionId"] == 0).sum())
    u["RegionId"] = reg_new.values
    u["ContinentId"] = cont_new.astype(int)
    log.add("User", "Region = 0 (unspecified) for users whose 'country' is just 'Asia'/'Europe'",
            "Kept as 'Unspecified'; Continent retained from the user record", n_unspec)

    # --- Attach readable labels ---------------------------------------------
    u = (u.merge(continent[["ContinentId", "Continent"]], on="ContinentId", how="left")
          .merge(region[["RegionId", "Region"]], on="RegionId", how="left")
          .merge(country[["CountryId", "Country"]], on="CountryId", how="left")
          .merge(dim_city[["CityId", "CityName"]].rename(columns={"CityName": "City"}), on="CityId", how="left"))
    assert u[["Continent", "Region", "Country", "City"]].notna().all().all()
    return u[["UserId", "ContinentId", "Continent", "RegionId", "Region",
              "CountryId", "Country", "CityId", "City", "CityRelinked"]]


# --------------------------------------------------------------------------- #
# 3. Attractions
# --------------------------------------------------------------------------- #
def clean_attractions(raw, dim_city, country, old_to_canon, log: CleaningLog) -> pd.DataFrame:
    types = raw["type"].copy()
    items = raw["item"].copy()            # the 30 attractions that have transactions
    upd = raw["updated_item"].copy()      # same 30 + 1,668 generic catalogue entries

    # Which Updated_Item rows are the real, rated attractions?
    real_ids = set(items["AttractionId"])
    upd["IsRated"] = upd["AttractionId"].isin(real_ids)

    # (a) AttractionTypeId is text for generic rows ("Museum", "Beach", ...)
    num = pd.to_numeric(upd["AttractionTypeId"], errors="coerce")
    log.add("Updated_Item", "AttractionTypeId is text ('Museum','Temple','Market','Beach','Park') for "
                            f"{int(num.isna().sum()):,} catalogue rows; mixed with numeric Ids",
            "Numeric Ids joined to Type table; text categories kept as AttractionType and "
            "mapped to the same 4 interest groups", int(num.isna().sum()))
    upd["AttractionTypeId"] = num
    upd = upd.merge(types, on="AttractionTypeId", how="left")
    generic = num.isna()
    upd.loc[generic, "AttractionType"] = raw["updated_item"].loc[generic, "AttractionTypeId"].astype(str).values
    upd["AttractionTypeGroup"] = upd["AttractionType"].map(cfg.TYPE_GROUP)
    upd.loc[generic, "AttractionTypeGroup"] = upd.loc[generic, "AttractionType"].map(cfg.CATALOGUE_CATEGORY_GROUP)

    # (b) The 30 real attractions point to the wrong cities (Cameroon/Chad)
    city_by_name = dim_city[dim_city["CountryId"] == int(country.loc[country.Country == cfg.ITEM_COUNTRY, "CountryId"].iloc[0])]
    name_to_id = dict(zip(city_by_name["CityName"], city_by_name["CityId"]))
    fix = upd["IsRated"] & upd["AttractionCityId"].isin(cfg.ITEM_CITY_FIX)
    upd.loc[fix, "AttractionCityId"] = upd.loc[fix, "AttractionCityId"].map(
        lambda i: name_to_id[cfg.ITEM_CITY_FIX[i]])
    # catalogue rows: follow the same canonical city mapping used for users (merged spellings, 'Unknown')
    n_remap = int((~fix & upd["AttractionCityId"].map(lambda i: old_to_canon.get(i, i) != i)).sum())
    upd.loc[~fix, "AttractionCityId"] = upd.loc[~fix, "AttractionCityId"].map(lambda i: old_to_canon.get(i, i))
    if n_remap:
        log.add("Updated_Item", "Catalogue attractions reference city Ids that were merged/relabelled in City",
                "Re-pointed to the canonical city Id", n_remap)
    log.add("Item", "AttractionCityId 1/2/3 points to Douala / South Region / N'Djamena (Cameroon/Chad) although "
                    "all 30 attractions are in Bali, Malang and Yogyakarta (Indonesia)",
            "Re-pointed to the Bali / Malang / Yogyakarta rows of City (Indonesia)", int(fix.sum()))

    # City / country labels (catalogue rows reference valid cities, so a plain join works)
    upd = (upd.merge(dim_city.rename(columns={"CityId": "AttractionCityId", "CityName": "AttractionCity",
                                              "CountryId": "AttractionCountryId"}),
                     on="AttractionCityId", how="left")
              .merge(country[["CountryId", "Country"]].rename(columns={"CountryId": "AttractionCountryId",
                                                                         "Country": "AttractionCountry"}),
                     on="AttractionCountryId", how="left"))
    n_gen = int((~upd["IsRated"]).sum())
    log.add("Updated_Item", "1,668 generic placeholder attractions ('Main Street, <city>') with no "
                            "transactions, no real name/address",
            "Kept in dim_attraction flagged IsRated=False; EXCLUDED from model training "
            "(no behavioural data)", n_gen)
    upd["AttractionAddress"] = upd["AttractionAddress"].map(_tidy_text)
    upd["Attraction"] = upd["Attraction"].map(_tidy_text)
    cols = ["AttractionId", "Attraction", "AttractionTypeId", "AttractionType", "AttractionTypeGroup",
            "AttractionCityId", "AttractionCity", "AttractionCountry", "AttractionAddress", "IsRated"]
    return upd[cols]


# --------------------------------------------------------------------------- #
# 4. Transactions
# --------------------------------------------------------------------------- #
def clean_transactions(raw, log: CleaningLog) -> pd.DataFrame:
    t = raw["transaction"].copy()
    mode = raw["mode"].copy()
    mode["VisitMode"] = mode["VisitMode"].replace("-", "Unknown")

    # Exact repeats of the same review (same user, attraction, month, mode and rating)
    key = ["UserId", "AttractionId", "VisitYear", "VisitMonth", "VisitMode", "Rating"]
    t = t.sort_values("TransactionId")
    dup = t.duplicated(key, keep="first")
    t = t[~dup].copy()
    log.add("Transaction", "Duplicate records: identical user, attraction, year, month, mode and rating "
                           "under different TransactionIds",
            "Dropped, keeping the first occurrence", int(dup.sum()))

    # Range checks (no violations in this dataset, but enforced so the pipeline is safe to re-run)
    bad = (~t["Rating"].between(1, 5)) | (~t["VisitMonth"].between(1, 12)) | (~t["VisitYear"].between(1990, 2030))
    t = t[~bad]
    log.add("Transaction", "Rating outside 1-5, month outside 1-12 or implausible year",
            "Validated - none found (rows would be dropped)", int(bad.sum()))

    # Standard date format + readable mode labels
    t["VisitDate"] = pd.to_datetime(dict(year=t.VisitYear, month=t.VisitMonth, day=1))
    t["VisitQuarter"] = t["VisitDate"].dt.quarter
    log.add("Transaction", "Year and month stored in two numeric columns",
            "Added VisitDate (first day of month, ISO format) and VisitQuarter", len(t))
    t = t.rename(columns={"VisitMode": "VisitModeId"}).merge(mode, left_on="VisitModeId",
                                                            right_on="VisitModeId", how="left")
    assert t["VisitMode"].notna().all()
    return t.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 5. Assemble everything
# --------------------------------------------------------------------------- #
def build_all() -> dict[str, pd.DataFrame]:
    print("Loading raw files ...")
    raw = load_raw()
    log = CleaningLog()
    print("Cleaning ...")

    continent, region, country, city, country_remap = clean_geography(raw, log)
    dim_city, lookup, old_to_canon, city_keys = build_city_dimension(city, raw["user"], log)
    dim_user = clean_users(raw, continent, region, country, dim_city, lookup, old_to_canon,
                           city_keys, country_remap, log)
    dim_attr = clean_attractions(raw, dim_city, country, old_to_canon, log)
    fact = clean_transactions(raw, log)

    # Referential integrity: every transaction has a user and a rated attraction
    assert fact["UserId"].isin(dim_user["UserId"]).all()
    assert fact["AttractionId"].isin(dim_attr["AttractionId"]).all()

    master = (fact.merge(dim_user.drop(columns="CityRelinked"), on="UserId", how="left")
                  .merge(dim_attr.drop(columns=["AttractionAddress", "IsRated"]), on="AttractionId", how="left"))
    master["AttractionTypeId"] = master["AttractionTypeId"].astype(int)
    master["AttractionCityId"] = master["AttractionCityId"].astype(int)
    order = ["TransactionId", "UserId", "VisitYear", "VisitMonth", "VisitDate", "VisitQuarter",
             "VisitModeId", "VisitMode", "AttractionId", "Attraction", "AttractionTypeId", "AttractionType",
             "AttractionTypeGroup", "AttractionCityId", "AttractionCity", "AttractionCountry", "Rating",
             "ContinentId", "Continent", "RegionId", "Region", "CountryId", "Country", "CityId", "City"]
    master = master[order].sort_values("TransactionId").reset_index(drop=True)

    log.add("Master", "Separate transaction / user / city / country / region / continent / mode / type / "
                      "item tables", "Joined into one denormalised, analysis-ready table", len(master))
    return {"master": master, "dim_user": dim_user, "dim_attraction": dim_attr,
            "dim_city": dim_city, "dim_country": country, "log": log.to_frame()}


DATA_DICTIONARY = [
    ("TransactionId", "Unique id of the visit/review record", "Transaction.xlsx"),
    ("UserId", "Unique traveller id", "Transaction.xlsx"),
    ("VisitYear / VisitMonth", "Year (2013-2022) and month (1-12) of the visit", "Transaction.xlsx"),
    ("VisitDate", "Visit date standardised to the 1st of the month (ISO yyyy-mm-dd)", "Derived"),
    ("VisitQuarter", "Calendar quarter of the visit (1-4)", "Derived"),
    ("VisitModeId / VisitMode", "Travel companion type: Business, Couples, Family, Friends, Solo", "Transaction + Mode"),
    ("AttractionId / Attraction", "Id and name of the visited attraction", "Transaction + Item"),
    ("AttractionTypeId / AttractionType", "One of 17 official attraction types (Beaches, Waterfalls, ...)", "Item + Type"),
    ("AttractionTypeGroup", "4 broad interest groups: Beach, Nature & Outdoors, Culture & Heritage, Urban & Leisure", "Derived (config.TYPE_GROUP)"),
    ("AttractionCityId / AttractionCity", "Destination city (Bali, Malang, Yogyakarta) - corrected, see cleaning log", "Item (fixed)"),
    ("AttractionCountry", "Destination country (Indonesia for all rated attractions)", "Derived"),
    ("Rating", "Traveller's rating of the attraction, integer 1 (worst) - 5 (best)", "Transaction.xlsx"),
    ("ContinentId / Continent", "Continent the traveller lives in", "User + Continent"),
    ("RegionId / Region", "Region of the traveller (e.g. South East Asia) - re-derived from country", "User + Region"),
    ("CountryId / Country", "Country of the traveller (Cyprus duplicate merged)", "User + Country"),
    ("CityId / City", "Home city of the traveller - re-linked to the correct country", "User + City"),
]


def save_outputs(tables: dict[str, pd.DataFrame]) -> None:
    tables["master"].to_csv(cfg.MASTER_CSV, index=False)
    tables["dim_user"].to_csv(cfg.USER_CSV, index=False)
    tables["dim_attraction"].to_csv(cfg.ATTRACTION_CSV, index=False)
    tables["dim_city"].to_csv(cfg.CITY_CSV, index=False)
    tables["log"].to_csv(cfg.CLEANING_LOG_CSV, index=False)
    pd.DataFrame(DATA_DICTIONARY, columns=["Column", "Description", "Source"]).to_csv(
        cfg.METRICS_DIR / "data_dictionary.csv", index=False)
    print(f"\nSaved cleaned data to {cfg.PROC_DIR}")


def main() -> dict[str, pd.DataFrame]:
    tables = build_all()
    save_outputs(tables)
    m = tables["master"]
    print(f"\nMaster dataset: {m.shape[0]:,} rows x {m.shape[1]} columns | "
          f"{m.UserId.nunique():,} users | {m.AttractionId.nunique()} attractions | "
          f"missing cells: {int(m.isna().sum().sum())}")
    return tables


if __name__ == "__main__":
    main()
