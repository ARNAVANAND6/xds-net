"""Grad-CAM, Grad-CAM++ and integrated gradients. The target is the class LOGIT (not the softmax probability
used in the original manuscript, whose gradient saturates for confident predictions)."""
import numpy as np
import tensorflow as tf


def cam_model(model, layer='attn_out'):
    """Maps input -> (feature maps before pooling, logits). Uses the backbone output or the attention output."""
    base = model.get_layer('backbone')
    target = model.get_layer(layer).output if layer in [l.name for l in model.layers] else base.get_output_at(-1)
    return tf.keras.Model(model.input, [target, model.output])


def grad_cam(cm, x, cls, pp=False):
    x = tf.cast(x, tf.float32)
    with tf.GradientTape() as t:
        fmap, z = cm(x, training=False)
        score = tf.gather(z, cls, axis=1, batch_dims=1)
    g = t.gradient(score, fmap)
    if pp:                                              # Grad-CAM++ closed form for the exp(score) target
        g2, g3 = g ** 2, g ** 3
        a = g2 / (2 * g2 + tf.reduce_sum(fmap, (1, 2), keepdims=True) * g3 + 1e-8)
        w = tf.reduce_sum(a * tf.nn.relu(g), (1, 2))
    else:
        w = tf.reduce_mean(g, (1, 2))
    cam = tf.nn.relu(tf.einsum('bhwc,bc->bhw', fmap, w))
    cam = tf.image.resize(cam[..., None], (224, 224))[..., 0]
    m = tf.reduce_max(cam, (1, 2), keepdims=True)
    return (cam / (m + 1e-8)).numpy()


def integrated_gradients(model, x, cls, steps=32):
    """x (1,224,224,1) 0-255, baseline = black. Returns |attribution| map (224,224)."""
    x = tf.cast(x, tf.float32)
    g = 0.
    for a in np.linspace(1 / steps, 1, steps):
        with tf.GradientTape() as t:
            xi = x * tf.constant(a, tf.float32)
            t.watch(xi)
            s = model(xi, training=False)[0, cls]
        g += t.gradient(s, xi)
    return np.abs((g * x / steps).numpy())[0, ..., 0]


def energy_fractions(cam, mask, head):
    """Share of CAM energy inside the brain mask, on the rest of the head (skull/scalp/orbits) and in background."""
    e = cam / (cam.sum() + 1e-8)
    return float(e[mask].sum()), float(e[head & ~mask].sum()), float(e[~head].sum())


def border_fraction(cam, w=20):
    b = np.ones_like(cam, bool)
    b[w:-w, w:-w] = False
    return float(cam[b].sum() / (cam.sum() + 1e-8))
