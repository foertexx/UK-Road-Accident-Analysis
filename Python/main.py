import argparse
from pathlib import Path

import pandas as pd

GUIDE_FILE = "dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx"
GUIDE_SHEET = "2024_code_list"
FILE_TEMPLATE = "dft-road-casualty-statistics-{table}-last-5-years{suffix}.csv"

# Columns to keep for each dataset
COLUMNS = {
    "collision": [
        "collision_index",
        "collision_year",
        "collision_ref_no",
        "location_northing_osgr",
        "location_easting_osgr",
        "longitude",
        "latitude",
        "police_force",
        "collision_severity",
        "enhanced_severity_collision",
        "number_of_vehicles",
        "number_of_casualties",
        "date",
        "day_of_week",
        "time",
        "speed_limit",
        "light_conditions",
        "weather_conditions",
        "road_type",
        "road_surface_conditions",
        "special_conditions_at_site",
        "urban_or_rural_area",
    ],
    "vehicle": [
        "collision_index",
        "collision_year",
        "collision_ref_no",
        "vehicle_reference",
        "vehicle_type",
        "age_of_driver",
        "age_band_of_driver",
        "sex_of_driver",
        "age_of_vehicle",
        "engine_capacity_cc",
        "propulsion_code",
        "vehicle_manoeuvre",
        "vehicle_location_restricted_lane",
        "junction_location",
        "first_point_of_impact",
        "vehicle_left_hand_drive",
        "generic_make_model",
    ],
    "casualty": [
        "collision_index",
        "vehicle_reference",
        "casualty_reference",
        "collision_year",
        "casualty_class",
        "sex_of_casualty",
        "age_of_casualty",
        "casualty_severity",
        "enhanced_casualty_severity",
        "casualty_type",
        "pedestrian_location",
        "pedestrian_movement",
    ],
}

# Real quantities, not category codes: -1 means missing, so leave it blank
NUMERIC_COLUMNS = [
    "number_of_vehicles",
    "number_of_casualties",
    "speed_limit",
    "age_of_driver",
    "age_of_vehicle",
    "engine_capacity_cc",
    "age_of_casualty",
]

# Decimal values: -1 means missing, so leave it blank
COORDINATE_COLUMNS = [
    "location_easting_osgr",
    "location_northing_osgr",
    "longitude",
    "latitude",
]


def normalise_names(columns: pd.Index) -> pd.Index:
    return (
        columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )


def clean_df(df_raw: pd.DataFrame, table_name: str) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = normalise_names(df.columns)

    wanted = COLUMNS[table_name]
    missing = [col for col in wanted if col not in df.columns]
    if missing:
        raise KeyError(
            f"{table_name}: columns not found: {missing}\n"
            f"Columns in the file: {list(df.columns)}"
        )

    df = df[wanted].copy()

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            df[col] = values.mask(values == -1).astype("Int64")

    for col in COORDINATE_COLUMNS:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            df[col] = values.mask(values == -1)

    # Convert day/month/year text to real dates (saved as YYYY-MM-DD)
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
        failed = (dates.isna() & df["date"].notna()).sum()
        if failed:
            print(
                f"WARNING: {table_name}: {failed} dates could not be converted")
        df["date"] = dates.dt.strftime("%Y-%m-%d")

    return df


def decoder(df: pd.DataFrame, df_guide: pd.DataFrame, table_name: str) -> pd.DataFrame:
    df = df.copy()
    df_guide = df_guide.replace(
        {"field name": {"enhanced_collision_severity": "enhanced_severity_collision"}}
    )

    guide = df_guide[df_guide["table"] == table_name]
    guide = guide.dropna(subset=["code/format", "label"]).copy()
    guide["code/format"] = pd.to_numeric(guide["code/format"], errors="coerce")
    guide = guide.dropna(subset=["code/format"])

    decoded_fields = []

    for field in guide["field name"].unique():
        if field not in df.columns or field in NUMERIC_COLUMNS + COORDINATE_COLUMNS:
            continue

        mapping = (
            guide[guide["field name"] == field]
            .set_index("code/format")["label"]
            .to_dict()
        )

        decoded = pd.to_numeric(df[field], errors="coerce").map(mapping)

        # Preserve unmatched values
        df[field] = decoded.where(decoded.notna(), df[field])
        decoded_fields.append(field)

    if decoded_fields:
        print(f"{table_name}: decoded {', '.join(decoded_fields)}")
    else:
        print(f"WARNING: {table_name}: nothing was decoded, check the guide")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean and decode the road datasets")
    parser.add_argument(
        "--table",
        choices=[*COLUMNS, "all"],
        default="all",
        help="Dataset to clean (default: all)",
    )
    parser.add_argument(
        "--input-dir", default=".", help="Folder containing the raw CSV files"
    )
    parser.add_argument(
        "--output-dir", default="cleaned", help="Folder for the cleaned CSV files"
    )
    parser.add_argument("--guide", default=GUIDE_FILE,
                        help="Path to the data guide")
    args = parser.parse_args()

    tables = list(COLUMNS) if args.table == "all" else [args.table]
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)

    in_paths = {
        table: in_dir / FILE_TEMPLATE.format(table=table, suffix="")
        for table in tables
    }

    # Check every input before processing any of them
    not_found = [str(path) for path in in_paths.values() if not path.exists()]
    if not_found:
        raise FileNotFoundError(f"Input files not found: {not_found}")

    df_guide = pd.read_excel(args.guide, sheet_name=GUIDE_SHEET)
    out_dir.mkdir(parents=True, exist_ok=True)

    for table_name, in_path in in_paths.items():
        # Read the IDs as text so they are not altered
        df_raw = pd.read_csv(
            in_path,
            dtype={"collision_index": str, "collision_ref_no": str},
            low_memory=False,
        )

        df_clean = clean_df(df_raw, table_name)
        df_decoded = decoder(df_clean, df_guide, table_name)

        out_path = out_dir / \
            FILE_TEMPLATE.format(table=table_name, suffix="-cleaned")
        df_decoded.to_csv(out_path, index=False)
        print(f"{table_name}: saved {out_path}")


if __name__ == "__main__":
    main()
