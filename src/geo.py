"""Country-name -> ISO-3 code lookup used for the choropleth map in the app (covers 98 %+ of travellers)."""

COUNTRY_ISO3 = {
    "Australia": "AUS", "United Kingdom": "GBR", "United States": "USA", "Indonesia": "IDN", "Singapore": "SGP",
    "India": "IND", "New Zealand": "NZL", "Malaysia": "MYS", "Canada": "CAN", "Netherlands": "NLD", "China": "CHN",
    "South Africa": "ZAF", "Poland": "POL", "United Arab Emirates": "ARE", "Germany": "DEU", "Thailand": "THA",
    "France": "FRA", "Philippines": "PHL", "Georgia": "GEO", "Belgium": "BEL", "Spain": "ESP", "Switzerland": "CHE",
    "Italy": "ITA", "Sweden": "SWE", "Denmark": "DNK", "Ireland": "IRL", "Japan": "JPN", "Norway": "NOR",
    "Romania": "ROU", "Finland": "FIN", "Vietnam": "VNM", "Egypt": "EGY", "Portugal": "PRT", "Bangladesh": "BGD",
    "Brazil": "BRA", "Turkey": "TUR", "South Korea": "KOR", "Qatar": "QAT", "Saudi Arabia": "SAU", "Greece": "GRC",
    "Sri Lanka": "LKA", "Czech Republic": "CZE", "Mexico": "MEX", "Russia": "RUS", "Taiwan": "TWN", "Hungary": "HUN",
    "Austria": "AUT", "Iran": "IRN", "Bulgaria": "BGR", "Slovenia": "SVN", "Estonia": "EST", "Cyprus": "CYP",
    "Croatia": "HRV", "Brunei Darussalam": "BRN", "Slovakia": "SVK", "Cambodia": "KHM", "Kuwait": "KWT",
    "Lithuania": "LTU", "Malta": "MLT", "Chile": "CHL", "Mauritius": "MUS", "Lebanon": "LBN", "Argentina": "ARG",
    "Jordan": "JOR", "Serbia": "SRB", "Oman": "OMN", "Latvia": "LVA", "Pakistan": "PAK", "Iceland": "ISL",
    "Nepal": "NPL", "Costa Rica": "CRI", "Luxembourg": "LUX", "Israel": "ISR", "Hong Kong": "HKG", "Bahrain": "BHR",
    "Maldives": "MDV", "Ukraine": "UKR", "Morocco": "MAR", "Colombia": "COL", "Myanmar": "MMR", "Fiji": "FJI",
    "Kenya": "KEN", "Tanzania": "TZA", "East Timor": "TLS", "Puerto Rico": "PRI", "Peru": "PER", "Ecuador": "ECU",
    "Guatemala": "GTM", "Panama": "PAN", "Nigeria": "NGA", "Republic of North Macedonia": "MKD", "Angola": "AGO",
    "Bosnia and Herzegovina": "BIH", "Palestine": "PSE", "Laos": "LAO", "Moldova": "MDA", "Kazakhstan": "KAZ",
    "Uzbekistan": "UZB", "Mongolia": "MNG", "Zimbabwe": "ZWE", "Ghana": "GHA", "Uganda": "UGA", "Zambia": "ZMB",
    "Venezuela": "VEN", "Uruguay": "URY", "Bolivia": "BOL", "Jamaica": "JAM", "Armenia": "ARM", "Azerbaijan": "AZE",
    "Belarus": "BLR", "Albania": "ALB", "Montenegro": "MNE", "Namibia": "NAM", "Botswana": "BWA", "Ethiopia": "ETH",
}

# Geographic centres of the three Indonesian destinations (for the destination map)
DESTINATION_COORDS = {"Bali": (-8.4095, 115.1889), "Malang": (-7.9666, 112.6326), "Yogyakarta": (-7.7956, 110.3695)}
