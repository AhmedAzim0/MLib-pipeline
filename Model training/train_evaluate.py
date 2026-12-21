"""Étape 7 - Entraînement et évaluation comparée des 6 algorithmes."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier, GBTClassifier,
                                       MultilayerPerceptronClassifier, FMClassifier,
                                       LinearSVC, OneVsRest)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Data"))
from load_data import load_data
from preparation_provisoire import prepare, split, prep_stages, N_FEATURES

SEED, K = 42, 5


def build_candidates():
    lr = LogisticRegression(maxIter=100)
    rf = RandomForestClassifier(seed=SEED)
    gbt = GBTClassifier(seed=SEED)
    mlp = MultilayerPerceptronClassifier(seed=SEED, maxIter=200)
    fm = FMClassifier(seed=SEED, maxIter=100, stepSize=0.01)
    svc = LinearSVC(maxIter=100)
    ovr = OneVsRest(classifier=svc)
    grid = ParamGridBuilder
    return {
        "LogisticRegression": (lr, grid().addGrid(lr.regParam, [0.01, 0.1]).build()),
        "RandomForest": (rf, grid().addGrid(rf.numTrees, [50, 100])
                         .addGrid(rf.maxDepth, [5, 8]).build()),
        "GBT": (gbt, grid().addGrid(gbt.maxIter, [30, 60])
                .addGrid(gbt.maxDepth, [3, 5]).build()),
        "MLP": (mlp, grid().addGrid(mlp.layers, [[N_FEATURES, 8, 2],
                                                 [N_FEATURES, 16, 8, 2]]).build()),
        "FM": (fm, grid().addGrid(fm.factorSize, [2, 4])
               .addGrid(fm.regParam, [0.01, 0.1]).build()),
        # la grille doit porter sur le LinearSVC passé à OneVsRest
        "OneVsRest(LinearSVC)": (ovr, grid().addGrid(ovr.classifier,
                                 [LinearSVC(maxIter=100, regParam=r) for r in (0.01, 0.1)]).build()),
    }


def auc_numpy(y, s):
    """AUC par la formule des rangs (ex aequo = rang moyen), rapide sur 14 000 lignes."""
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def evaluate(model, test):
    pred = model.transform(test).cache()
    auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred)
    rows = pred.select("label", "prediction",
                       vector_to_array("rawPrediction")[1].alias("score")).toPandas()
    pred.unpersist()

    y, p, s = (rows[c].to_numpy() for c in ("label", "prediction", "score"))
    tp = ((p == 1) & (y == 1)).sum()
    tn = ((p == 0) & (y == 0)).sum()
    fp = ((p == 1) & (y == 0)).sum()
    fn = ((p == 0) & (y == 1)).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    rng = np.random.default_rng(SEED)
    boot = [auc_numpy(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]
    low, high = np.percentile(boot, [2.5, 97.5])

    return {"auc_test": float(auc), "ic95_bas": float(low), "ic95_haut": float(high),
            "accuracy": float((tp + tn) / len(y)), "precision": float(precision),
            "sensibilite": float(recall), "specificite": float(tn / max(tn + fp, 1)),
            "f1": float(2 * precision * recall / max(precision + recall, 1e-9))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="sous-ensemble des modèles")
    ap.add_argument("--sample", type=float, default=1.0, help="fraction pour un essai rapide")
    args = ap.parse_args()

    spark = (SparkSession.builder.appName("Cardio-Entrainement")
             .master("local[4]")
             .config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    df = load_data(spark)
    if args.sample < 1:
        df = df.sample(fraction=args.sample, seed=SEED)
    train, test = split(prepare(df), K, SEED)
    train, test = train.cache(), test.cache()
    print(f"Train : {train.count()} | Test : {test.count()}")

    evaluator = BinaryClassificationEvaluator(metricName="areaUnderROC")
    candidates = build_candidates()
    results, fitted = [], {}

    for name in args.models or candidates:
        est, grid = candidates[name]
        pipeline = Pipeline(stages=prep_stages() + [est])
        cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,
                            foldCol="fold", numFolds=K, parallelism=2, seed=SEED)
        t0 = time.time()
        cvm = cv.fit(train)
        cv_time = time.time() - t0
        best = int(np.argmax(cvm.avgMetrics))

        # temps d'UN seul entraînement avec les meilleurs paramètres
        t0 = time.time()
        pipeline.fit(train, grid[best])
        fit_time = time.time() - t0

        fitted[name] = cvm.bestModel
        r = {"modele": name, "auc_cv": float(cvm.avgMetrics[best]),
             "auc_cv_std": float(cvm.stdMetrics[best]),
             "temps_cv_s": round(cv_time, 1), "temps_fit_s": round(fit_time, 1)}
        r.update(evaluate(cvm.bestModel, test))
        results.append(r)
        print(f"{name} terminé : AUC CV={r['auc_cv']:.4f} ({r['temps_cv_s']} s)")

    # Le champion est choisi sur la CV, jamais sur le test
    results.sort(key=lambda r: -r["auc_cv"])
    champion = results[0]["modele"]

    lines = ["| Modèle | AUC CV | AUC test | IC 95 % | Accuracy | Précision | Sensib. | Spécif. | F1 | CV (s) | Fit (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r['modele']} | {r['auc_cv']:.4f} ± {r['auc_cv_std']:.4f} | {r['auc_test']:.4f} "
            f"| {r['ic95_bas']:.3f}-{r['ic95_haut']:.3f} | {r['accuracy']:.3f} | {r['precision']:.3f} "
            f"| {r['sensibilite']:.3f} | {r['specificite']:.3f} | {r['f1']:.3f} "
            f"| {r['temps_cv_s']} | {r['temps_fit_s']} |")
    table = "\n".join(lines)
    print(table)
    print("Champion (moyenne CV) :", champion)

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    (out / "benchmark.md").write_text(table + "\n", encoding="utf-8")
    (out / "benchmark.json").write_text(
        json.dumps({"champion": champion, "resultats": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    # L'étape 8 (sauvegarde du champion) peut utiliser fitted[champion]
    spark.stop()


if __name__ == "__main__":
    main()
