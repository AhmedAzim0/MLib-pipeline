import time, json, random
from pyspark.sql import SparkSession


spark = (
SparkSession.builder
.appName("TP05-Maladies-Cardiovasculaires")
.master("local[4]")
# 1 190 lignes = quelques dizaines de Ko : 1 Go de tas suffit largement.
# La mémoire libérée profite au noyau Jupyter et à l'OS du conteneur.
.config("spark.driver.memory", "1g")
# Petit jeu : 4 partitions. Avec 200, chaque groupBy lancerait 200 tâches vides.
.config("spark.sql.shuffle.partitions", "4")
.config("spark.default.parallelism", "4")
.config("spark.sql.adaptive.enabled", "true")
.config("spark.local.dir", "/data/tmp/spark")
.getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")
DATA = "/data/heart"
MODELS = "/models"
SEED = 42
print("Spark", spark.version)

"""Étape 2 - Chargement et vérification de cardio_train.csv."""
import os
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType

DATA_PATH = os.getenv("DATA_PATH", str(Path(__file__).parent / "heart" / "cardio_train.csv"))

SCHEMA = StructType([
    StructField("id", IntegerType()),
    StructField("age", IntegerType()),          # en JOURS
    StructField("gender", IntegerType()),       # 1 / 2
    StructField("height", IntegerType()),       # cm
    StructField("weight", DoubleType()),        # kg
    StructField("ap_hi", IntegerType()),        # tension systolique
    StructField("ap_lo", IntegerType()),        # tension diastolique
    StructField("cholesterol", IntegerType()),  # 1, 2, 3
    StructField("gluc", IntegerType()),         # 1, 2, 3
    StructField("smoke", IntegerType()),        # 0 / 1
    StructField("alco", IntegerType()),         # 0 / 1
    StructField("active", IntegerType()),       # 0 / 1
    StructField("cardio", IntegerType()),       # cible 0 / 1
])


def load_data(spark, path=DATA_PATH):
    # enforceSchema=false : Spark vérifie que l'en-tête correspond aux noms du schéma
    # FAILFAST : arrêt immédiat si une valeur ne respecte pas son type
    return (spark.read
            .option("header", "true")
            .option("sep", ";")
            .option("enforceSchema", "false")
            .option("mode", "FAILFAST")
            .schema(SCHEMA)
            .csv(path))


def check_data(df):
    n = df.count()
    print(f"{n} lignes, {len(df.columns)} colonnes")
    df.printSchema()
    df.show(5)

    print("Valeurs manquantes :")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()

    print("Statistiques :")
    df.select("age", "height", "weight", "ap_hi", "ap_lo").describe().show()

    for c in ["gender", "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]:
        df.groupBy(c).count().orderBy(c).show()

    print("Doublons sur id :", n - df.select("id").distinct().count())
    print("Doublons hors id :", n - df.drop("id").distinct().count())

    print("Valeurs suspectes (à traiter à l'étape de nettoyage) :")
    df.select(
        F.sum((~F.col("ap_hi").between(60, 250)).cast("int")).alias("ap_hi_hors_60_250"),
        F.sum((~F.col("ap_lo").between(30, 180)).cast("int")).alias("ap_lo_hors_30_180"),
        F.sum((F.col("ap_lo") >= F.col("ap_hi")).cast("int")).alias("ap_lo>=ap_hi"),
        F.sum((~F.col("height").between(120, 220)).cast("int")).alias("taille_suspecte"),
        F.sum((~F.col("weight").between(35, 200)).cast("int")).alias("poids_suspect"),
    ).show()


if __name__ == "__main__":
    spark = (SparkSession.builder.appName("Cardio-Chargement")
             .master("local[*]").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    check_data(load_data(spark))
    spark.stop()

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

