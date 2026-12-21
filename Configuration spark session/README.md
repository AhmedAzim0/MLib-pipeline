# SparkSession Configuration – Cardiovascular Disease Dataset

## Overview
Initializes a lightweight PySpark environment for processing a small cardiovascular disease dataset (1,190 rows) inside Docker (8 GB RAM).

## Configuration

| Parameter | Value | Description |
|---|---|---|
| `appName` | `TP05-Maladies-Cardiovasculaires` | Spark application name |
| `master` | `local[4]` | Local execution using 4 threads |
| `spark.driver.memory` | `1g` | Allocates 1 GB to the Spark driver |
| `spark.sql.shuffle.partitions` | `4` | Default partitions for SQL shuffle operations |
| `spark.default.parallelism` | `4` | Default parallelism for certain RDD operations |
| `spark.sql.adaptive.enabled` | `true` | Enables Adaptive Query Execution (AQE) |
| `spark.local.dir` | `/data/tmp/spark` | Temporary directory for Spark files |

## Additional Variables

- `DATA = "/data/heart"`: Dataset directory.
- `MODELS = "/models"`: Directory for saving trained models.
- `SEED = 42`: Ensures reproducibility in random operations and dataset splitting..

## Logging & Initialization

- `getOrCreate()`: Creates a SparkSession or reuses an existing one.
- `setLogLevel("WARN")`: Reduces unnecessary Spark logs.
- `spark.version`: Displays the installed Spark version.

## Key Concepts

- **SparkSession:** Entry point for PySpark operations.
- **Driver:** Coordinates Spark execution.
- **Partitions:** Divide data into smaller processing units.
- **Shuffle:** Redistributes data between partitions.
- **AQE:** Optimizes execution plans using runtime statistics.
- **Seed:** Makes random operations reproducible.

## Why This Configuration?

Since the dataset contains only 1,190 rows, the configuration minimizes unnecessary resource consumption and execution overhead while retaining Spark's parallel processing capabilities.

**Note:** Pandas would generally be simpler and faster for a dataset this small. PySpark is used here to practice distributed data processing and MLlib.