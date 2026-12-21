"""
Step 3 - Data Cleaning
Dataset: cardio_train.csv

Operations:
1. Remove duplicate records.
2. Validate blood pressure.
3. Validate height and weight.
4. Validate categorical values.
5. Validate missing values.
6. Convert age from days to years.
7. Generate a detailed data quality report.
"""

from functools import reduce
from operator import or_
from pathlib import Path
import shutil

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def clean_data(df: DataFrame) -> DataFrame:
    """
    Clean the raw cardio dataset.

    Args:
        df: Raw PySpark DataFrame.

    Returns:
        Cleaned PySpark DataFrame with age expressed in years.
    """

    # ==================================================
    # 1. INITIAL STATISTICS
    # ==================================================

    initial_count = df.count()

    # ==================================================
    # 2. REMOVE DUPLICATES
    # Ignore ID because identical records may have
    # different identifiers.
    # ==================================================

    columns_without_id = [c for c in df.columns if c != "id"]

    deduplicated_df = df.dropDuplicates(columns_without_id)

    deduplicated_count = deduplicated_df.count()

    duplicates_removed = initial_count - deduplicated_count

    # ==================================================
    # 3. DATA VALIDATION RULES
    # ==================================================

    invalid_rules = {
        "missing_values": reduce(
            or_,
            [F.col(c).isNull() for c in df.columns]
        ),

        "invalid_age": (
            F.col("age").isNull() | (F.col("age") <= 0)
        ),

        "invalid_ap_hi": ~(
            F.col("ap_hi").isNotNull()
            & F.col("ap_hi").between(60, 250)
        ),

        "invalid_ap_lo": ~(
            F.col("ap_lo").isNotNull()
            & F.col("ap_lo").between(30, 180)
        ),

        "invalid_bp_order": (
            F.col("ap_hi").isNotNull()
            & F.col("ap_lo").isNotNull()
            & (F.col("ap_lo") >= F.col("ap_hi"))
        ),

        "invalid_height": ~(
            F.col("height").isNotNull()
            & F.col("height").between(120, 220)
        ),

        "invalid_weight": ~(
            F.col("weight").isNotNull()
            & F.col("weight").between(35, 200)
        ),

        "invalid_gender": ~F.col("gender").isin(1, 2),

        "invalid_cholesterol": ~F.col("cholesterol").isin(1, 2, 3),

        "invalid_gluc": ~F.col("gluc").isin(1, 2, 3),

        "invalid_smoke": ~F.col("smoke").isin(0, 1),

        "invalid_alco": ~F.col("alco").isin(0, 1),

        "invalid_active": ~F.col("active").isin(0, 1),

        "invalid_target": ~F.col("cardio").isin(0, 1),
    }

    # ==================================================
    # 4. COUNT INVALID RECORDS
    # Individual categories may overlap.
    # ==================================================

    quality_metrics = deduplicated_df.agg(
        *[
            F.sum(condition.cast("long")).alias(name)
            for name, condition in invalid_rules.items()
        ]
    ).first().asDict()

    # A record is invalid if it violates at least one rule.
    any_invalid = reduce(or_, list(invalid_rules.values()))

    invalid_records = deduplicated_df.filter(any_invalid).count()

    # ==================================================
    # 5. FILTER INVALID RECORDS
    # ==================================================

    cleaned_df = deduplicated_df.filter(~any_invalid)

    final_count = cleaned_df.count()

    invalid_records_removed = deduplicated_count - final_count

    # ==================================================
    # 6. CONVERT AGE FROM DAYS TO YEARS
    # ==================================================

    cleaned_df = cleaned_df.withColumn(
        "age",
        F.round(F.col("age") / 365.25, 2)
    )

    # ==================================================
    # 7. DETAILED DATA CLEANING REPORT
    # ==================================================

    print("\n" + "=" * 55)
    print("              DATA CLEANING REPORT")
    print("=" * 55)

    print(f"Initial records             : {initial_count}")
    print(f"Duplicate records removed   : {duplicates_removed}")
    print(f"Records after deduplication : {deduplicated_count}")

    print("\n--- INVALID RECORDS BY CATEGORY ---")

    for name, count in quality_metrics.items():
        print(f"{name:<27}: {count or 0}")

    print("\n--- FINAL RESULTS ---")

    print(f"Invalid records removed     : {invalid_records_removed}")
    print(f"Final records               : {final_count}")
    print(f"Total records removed       : {initial_count - final_count}")

    retention_rate = (
        (final_count / initial_count) * 100
        if initial_count > 0 else 0
    )

    print(f"Data retention rate         : {retention_rate:.2f}%")

    print("=" * 55 + "\n")

    return cleaned_df
def save_cleaned_data(df: DataFrame) -> None:
    """
    Save the cleaned DataFrame as a single CSV file.
    """

    output_dir = Path(__file__).parent / "Cleaned Data"
    temp_dir = output_dir / "temp_export"
    final_file = output_dir / "cardio_cleaned.csv"

    # Remove previous export
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    if final_file.exists():
        final_file.unlink()

    # Export as a single CSV partition
    (
        df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .option("sep", ";")
        .csv(str(temp_dir))
    )

    # Locate generated CSV
    csv_files = list(temp_dir.glob("part-*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV file was generated.")

    # Rename Spark output
    shutil.move(str(csv_files[0]), str(final_file))

    # Remove temporary directory
    shutil.rmtree(temp_dir)

    print(f"Cleaned dataset saved to: {final_file}")
    print(f"Exported records: {df.count()}")