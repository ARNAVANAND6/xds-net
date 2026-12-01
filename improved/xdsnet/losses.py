import numpy as np
import tensorflow as tf


def class_weights(y, k=4, cap=8.0):
    n = np.bincount(y, minlength=k)
    return np.minimum(len(y) / (k * np.maximum(n, 1)), cap).astype('float32')


def make_loss(name, y_train, k=4, gamma=2.0):
    """name: ce | weighted | focal"""
    w = tf.constant(class_weights(y_train, k) if name == 'weighted' else np.ones(k, 'float32'))

    def fn(y, logits):
        lpt = tf.reduce_sum(tf.nn.log_softmax(logits) * tf.one_hot(y, k), -1)
        f = tf.pow(1 - tf.exp(lpt), gamma) if name == 'focal' else 1.
        return tf.reduce_mean(-lpt * f * tf.gather(w, y))
    return fn
