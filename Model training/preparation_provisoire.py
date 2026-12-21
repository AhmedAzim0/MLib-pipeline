"""PROVISOIRE : remplace les étapes 3 à 6 tant que l'équipe ne les a pas poussées."""
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import OneHotEncoder, VectorAssembler, StandardScaler

NUM = ["age_years", "height", "weight", "ap_hi", "ap_lo"]
BIN = ["gender_bin", "smoke", "alco", "active"]
CAT = ["cholesterol_idx", "gluc_idx"]
N_FEATURES = len(NUM) + len(BIN) + 2 * len(CAT)  # 3 modalités - 1 (dropLast)


def prepare(df):
    return (df.drop("id").dropDuplicates()
            .filter(F.col("ap_hi").between(60, 250) & F.col("ap_lo").between(30, 180)
                    & (F.col("ap_lo") < F.col("ap_hi"))
                    & F.col("height").between(120, 220) & F.col("weight").between(35, 200))
            .withColumn("age_years", F.col("age") / 365.25)
            .withColumn("gender_bin", F.col("gender") - 1)
            .withColumn("cholesterol_idx", F.col("cholesterol") - 1)
            .withColumn("gluc_idx", F.col("gluc") - 1)
            .withColumn("label", F.col("cardio").cast("double")))


def split(df, k=5, seed=42):
    """Test stratifié de 20 % + colonne fold (k plis stratifiés) sur le train."""
    w = Window.partitionBy("label").orderBy(F.rand(seed))
    num = df.withColumn("rn", F.row_number().over(w))
    test = num.filter(F.col("rn") % 5 == 0).drop("rn")
    train = num.filter(F.col("rn") % 5 != 0).drop("rn")
    w2 = Window.partitionBy("label").orderBy(F.rand(seed + 1))
    train = train.withColumn("fold", ((F.row_number().over(w2) - 1) % k).cast("int"))
    return train, test


def prep_stages():
    ohe = [c.replace("_idx", "_ohe") for c in CAT]
    return [OneHotEncoder(inputCols=CAT, outputCols=ohe),
            VectorAssembler(inputCols=NUM + BIN + ohe, outputCol="features_raw"),
            StandardScaler(inputCol="features_raw", outputCol="features",
                           withMean=True, withStd=True)]
