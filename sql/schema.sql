-- ============================================================================
-- Tourism Experience Analytics - star schema (SQLite dialect, portable to PostgreSQL/MySQL)
-- Loaded by src/sql_analysis.py from the CLEANED dataset.
-- ============================================================================
DROP TABLE IF EXISTS fact_transaction;
DROP TABLE IF EXISTS dim_user;
DROP TABLE IF EXISTS dim_attraction;
DROP TABLE IF EXISTS dim_user_segment;

CREATE TABLE dim_user (
    UserId       INTEGER PRIMARY KEY,
    ContinentId  INTEGER NOT NULL,  Continent TEXT NOT NULL,
    RegionId     INTEGER NOT NULL,  Region    TEXT NOT NULL,
    CountryId    INTEGER NOT NULL,  Country   TEXT NOT NULL,
    CityId       INTEGER NOT NULL,  City      TEXT NOT NULL
);

CREATE TABLE dim_attraction (
    AttractionId        INTEGER PRIMARY KEY,
    Attraction          TEXT    NOT NULL,
    AttractionTypeId    REAL,                 -- NULL for generic catalogue entries
    AttractionType      TEXT    NOT NULL,
    AttractionTypeGroup TEXT    NOT NULL,
    AttractionCityId    INTEGER NOT NULL,
    AttractionCity      TEXT    NOT NULL,
    AttractionCountry   TEXT    NOT NULL,
    AttractionAddress   TEXT,
    IsRated             INTEGER NOT NULL      -- 1 = has transactions (30 attractions)
);

CREATE TABLE fact_transaction (
    TransactionId INTEGER PRIMARY KEY,
    UserId        INTEGER NOT NULL REFERENCES dim_user(UserId),
    AttractionId  INTEGER NOT NULL REFERENCES dim_attraction(AttractionId),
    VisitYear     INTEGER NOT NULL CHECK (VisitYear BETWEEN 1990 AND 2030),
    VisitMonth    INTEGER NOT NULL CHECK (VisitMonth BETWEEN 1 AND 12),
    VisitDate     TEXT    NOT NULL,           -- ISO yyyy-mm-01
    VisitQuarter  INTEGER NOT NULL,
    VisitModeId   INTEGER NOT NULL,
    VisitMode     TEXT    NOT NULL,
    Rating        INTEGER NOT NULL CHECK (Rating BETWEEN 1 AND 5)
);

CREATE TABLE dim_user_segment (
    UserId      INTEGER PRIMARY KEY REFERENCES dim_user(UserId),
    Segment     INTEGER NOT NULL,
    SegmentName TEXT    NOT NULL
);

CREATE INDEX ix_fact_user       ON fact_transaction(UserId);
CREATE INDEX ix_fact_attraction ON fact_transaction(AttractionId);
CREATE INDEX ix_fact_year_month ON fact_transaction(VisitYear, VisitMonth);
CREATE INDEX ix_user_country    ON dim_user(Country);
