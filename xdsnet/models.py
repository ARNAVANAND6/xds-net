"""Model zoo: backbones, attention blocks and classification heads (TensorFlow 2.10 / Keras 2).

Every model is   input(0..255 RGB) -> augmentation -> backbone preprocessing -> backbone
-> [attention] -> head -> logits -> softmax.

It is built from two sub-models so Grad-CAM can differentiate the class LOGIT with
respect to the backbone's final activation map:
    feature_extractor : image  -> final backbone activation map (B, h, w, C)
    classifier        : map    -> logits (B, K)       (attention + head live here)
Weights are saved in TensorFlow checkpoint format and re-loaded by rebuilding from the
saved config, which avoids Lambda-layer serialisation and HDF5 weight-order issues.
"""
from __future__ import annotations

import tensorflow as tf

L = tf.keras.layers

# backbone name -> (constructor, preprocess_input, default number of layers to fine-tune)
BACKBONES = {
    "densenet121": (tf.keras.applications.DenseNet121, tf.keras.applications.densenet.preprocess_input),
    "resnet50": (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input),
    "efficientnetb0": (tf.keras.applications.EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input),
    "mobilenetv2": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
}


# ----------------------------------------------------------------------------- attention
class SEBlock(L.Layer):
    """Squeeze-and-Excitation (Hu et al., CVPR 2018) on a (B,h,w,C) map."""

    def __init__(self, ratio=16, **kw):
        super().__init__(**kw)
        self.ratio = ratio

    def build(self, shape):
        c = int(shape[-1])
        self.fc1 = L.Dense(max(8, c // self.ratio), activation="relu", name="se_fc1")
        self.fc2 = L.Dense(c, activation="sigmoid", name="se_fc2")
        super().build(shape)

    def call(self, x):
        s = tf.reduce_mean(x, axis=[1, 2])
        s = self.fc2(self.fc1(s))
        return x * s[:, None, None, :]

    def get_config(self):
        return {**super().get_config(), "ratio": self.ratio}


class CBAMBlock(L.Layer):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018): channel then spatial."""

    def __init__(self, ratio=16, kernel=7, **kw):
        super().__init__(**kw)
        self.ratio, self.kernel = ratio, kernel

    def build(self, shape):
        c = int(shape[-1])
        self.mlp1 = L.Dense(max(8, c // self.ratio), activation="relu", name="cbam_mlp1")
        self.mlp2 = L.Dense(c, name="cbam_mlp2")
        self.conv = L.Conv2D(1, self.kernel, padding="same", activation="sigmoid", name="cbam_spatial")
        super().build(shape)

    def call(self, x):
        avg = self.mlp2(self.mlp1(tf.reduce_mean(x, axis=[1, 2])))
        mx = self.mlp2(self.mlp1(tf.reduce_max(x, axis=[1, 2])))
        x = x * tf.sigmoid(avg + mx)[:, None, None, :]
        sp = tf.concat([tf.reduce_mean(x, -1, keepdims=True), tf.reduce_max(x, -1, keepdims=True)], -1)
        return x * self.conv(sp)

    def get_config(self):
        return {**super().get_config(), "ratio": self.ratio, "kernel": self.kernel}


# ----------------------------------------------------------------------------- builders
def _augmentation(cfg, seed):
    aug = cfg.get("augmentation", {})
    layers = []
    if aug.get("flip", True):
        layers.append(L.RandomFlip("horizontal", seed=seed))
    if aug.get("rotation", 0.03):
        layers.append(L.RandomRotation(aug.get("rotation", 0.03), seed=seed + 1))
    if aug.get("zoom", 0.06):
        layers.append(L.RandomZoom(aug.get("zoom", 0.06), seed=seed + 2))
    if aug.get("contrast", 0.08):
        layers.append(L.RandomContrast(aug.get("contrast", 0.08), seed=seed + 3))
    return tf.keras.Sequential(layers, name="augmentation")


def _head(x, cfg, n_classes):
    head = cfg.get("head", "v4")
    if head == "v4":  # exactly the head reported in the paper (532,996 parameters)
        x = L.GlobalAveragePooling2D()(x)
        x = L.BatchNormalization()(x)
        x = L.Dropout(0.30)(x)
        x = L.Dense(512, activation="relu")(x)
        x = L.BatchNormalization()(x)
        x = L.Dropout(0.45)(x)
    elif head == "light":  # smaller head: GAP -> dropout -> 256 -> dropout
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(0.30)(x)
        x = L.Dense(256, activation="relu")(x)
        x = L.Dropout(0.40)(x)
    elif head == "gapgmp":  # average + max pooled descriptor
        x = L.Concatenate()([L.GlobalAveragePooling2D()(x), L.GlobalMaxPooling2D()(x)])
        x = L.BatchNormalization()(x)
        x = L.Dropout(0.30)(x)
        x = L.Dense(256, activation="relu")(x)
        x = L.Dropout(0.40)(x)
    elif head == "linear":  # GAP -> dropout -> linear (lowest-capacity reference)
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(0.30)(x)
    else:
        raise ValueError(f"unknown head {head}")
    return L.Dense(n_classes, name="logits")(x)


def build_model(cfg: dict, n_classes: int, seed: int = 0):
    """Returns (model, feature_extractor, classifier, backbone)."""
    name = cfg.get("backbone", "densenet121")
    ctor, prep = BACKBONES[name]
    h, w = cfg.get("img_size", [224, 224])
    backbone = ctor(include_top=False, weights=cfg.get("pretrained", "imagenet"), input_shape=(h, w, 3))
    backbone.trainable = False

    inp = tf.keras.Input((h, w, 3), name="rgb_0_255")
    x = _augmentation(cfg, seed)(inp)
    x = L.Lambda(lambda t: prep(t), name=f"{name}_preprocess")(x)
    fmap = backbone(x, training=False)  # BN layers of the backbone always use ImageNet statistics
    feature_extractor = tf.keras.Model(inp, fmap, name="feature_extractor")

    f_in = tf.keras.Input(fmap.shape[1:], name="feature_map")
    y = f_in
    att = cfg.get("attention", "none")
    if att == "se":
        y = SEBlock(cfg.get("attention_ratio", 16), name="se")(y)
    elif att == "cbam":
        y = CBAMBlock(cfg.get("attention_ratio", 16), name="cbam")(y)
    elif att != "none":
        raise ValueError(att)
    logits = _head(y, cfg, n_classes)
    classifier = tf.keras.Model(f_in, logits, name="classifier")

    probs = L.Activation("softmax", name="probabilities", dtype="float32")(classifier(feature_extractor(inp)))
    model = tf.keras.Model(inp, probs, name=f"xds_{name}_{att}_{cfg.get('head', 'v4')}")
    return model, feature_extractor, classifier, backbone


def set_finetune(backbone, cfg) -> int:
    """Unfreeze the deepest layers of the backbone, keeping every BatchNormalization frozen.
    Uses fine_tune_last_n if given, else fine_tune_fraction of the backbone's layers."""
    n_layers = len(backbone.layers)
    n = cfg.get("fine_tune_last_n")
    if n is None:
        n = int(round(n_layers * cfg.get("fine_tune_fraction", 0.14)))
    n = min(n, n_layers)
    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= n_layers - n and not isinstance(layer, L.BatchNormalization)
    return n


def count_params(model) -> dict:
    import numpy as np
    tr = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    nt = int(sum(np.prod(v.shape) for v in model.non_trainable_weights))
    return {"total": tr + nt, "trainable": tr, "non_trainable": nt}


def flops_per_image(model, img_size=(224, 224)):
    """Forward-pass FLOPs (multiply-adds x2) via the TF profiler; None if unavailable."""
    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        fn = tf.function(lambda x: model(x, training=False))
        conc = fn.get_concrete_function(tf.TensorSpec([1, *img_size, 3], tf.float32))
        frozen = convert_variables_to_constants_v2(conc)
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        info = tf.compat.v1.profiler.profile(graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(),
                                             cmd="op", options=opts)
        return int(info.total_float_ops)
    except Exception as exc:  # profiler APIs vary between builds
        print("FLOP count unavailable:", exc)
        return None
