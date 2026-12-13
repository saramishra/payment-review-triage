import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_logistic(train, labels, positive_weight):
    model = LogisticRegression(class_weight={0: 1.0, 1: positive_weight}, max_iter=1_000)
    return model.fit(train["numeric"], labels)


def fit_lightgbm(train, y_train, validation, y_validation, categories, positive_weight, seed):
    import lightgbm as lgb

    model = lgb.LGBMClassifier(
        objective="binary", metric="average_precision", n_estimators=500, learning_rate=0.05,
        num_leaves=31, min_child_samples=30, reg_lambda=1.0, scale_pos_weight=positive_weight,
        n_jobs=4, random_state=seed, verbosity=-1,
    )
    model.fit(train, y_train, eval_set=[(validation, y_validation)],
              categorical_feature=list(categories), callbacks=[lgb.early_stopping(35, verbose=False)])
    return model.booster_


def fit_keras(train, y_train, validation, y_validation, schema, positive_weight, seed, epochs):
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    numeric = keras.Input(shape=(train["numeric"].shape[1],), name="numeric")
    inputs = {"numeric": numeric}
    features = [numeric]
    for index, vocabulary in enumerate(schema["categories"].values()):
        name = f"category_{index}"
        category = keras.Input(shape=(1,), dtype="int32", name=name)
        inputs[name] = category
        cardinality = len(vocabulary) + 2
        dimension = min(24, max(2, round(cardinality ** 0.5)))
        embedded = keras.layers.Embedding(cardinality, dimension, name=f"embedding_{index}")(category)
        known = keras.ops.cast(keras.ops.greater_equal(category, 2), "float32")
        features.append(keras.layers.Flatten()(embedded) * known)
        features.append(keras.ops.cast(keras.ops.equal(category, 0), "float32"))
    combined = keras.layers.Concatenate()(features) if len(features) > 1 else numeric
    hidden = keras.layers.Dense(64, activation="relu")(combined)
    hidden = keras.layers.Dropout(0.2)(hidden)
    hidden = keras.layers.Dense(32, activation="relu")(hidden)
    score = keras.layers.Dense(1, activation="sigmoid", name="fraud_score")(hidden)
    model = keras.Model(inputs, score, name="fraud_mlp")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    model.fit(
        train, y_train, validation_data=(validation, y_validation), batch_size=512, epochs=epochs,
        class_weight={0: 1.0, 1: positive_weight},
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4,
                                                 restore_best_weights=True)],
        verbose=2,
    )
    return model


def predict(model_name, model, inputs):
    tree, neural = inputs
    if model_name == "lightgbm":
        return np.asarray(model.predict(tree, num_threads=4))
    if model_name == "keras":
        return model.predict(neural, batch_size=2048, verbose=0).reshape(-1)
    raise ValueError(f"Unknown model: {model_name}")


def load_model(model_name, directory):
    if model_name == "lightgbm":
        import lightgbm as lgb

        return lgb.Booster(model_file=str(directory / "lightgbm.txt"))
    if model_name == "keras":
        from tensorflow import keras

        model = keras.models.model_from_json((directory / "keras.json").read_text(encoding="utf-8"))
        model.load_weights(directory / "keras.weights.h5")
        return model
    raise ValueError(f"Unknown model: {model_name}")
