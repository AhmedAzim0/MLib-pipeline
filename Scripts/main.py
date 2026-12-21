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

