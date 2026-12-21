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