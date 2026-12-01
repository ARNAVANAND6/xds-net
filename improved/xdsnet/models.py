"""Model definitions. Every model takes raw 0-255 (B,224,224,1) input and returns logits."""
import tensorflow as tf
L = tf.keras.layers
APPS = tf.keras.applications
REG = {'densenet121': (APPS.DenseNet121, APPS.densenet.preprocess_input),
       'resnet50': (APPS.ResNet50, APPS.resnet50.preprocess_input),
       'efficientnetb0': (APPS.EfficientNetB0, APPS.efficientnet.preprocess_input),
       'mobilenetv2': (APPS.MobileNetV2, APPS.mobilenet_v2.preprocess_input)}


def se(x, r=16):
    c = x.shape[-1]
    s = L.GlobalAveragePooling2D(keepdims=True)(x)
    s = L.Dense(c // r, activation='relu')(s)
    return L.Multiply(name='attn_out')([x, L.Dense(c, activation='sigmoid')(s)])


def cbam(x, r=16):
    c = x.shape[-1]
    d1, d2 = L.Dense(c // r, activation='relu'), L.Dense(c)
    a = d2(d1(L.GlobalAveragePooling2D(keepdims=True)(x)))
    m = d2(d1(L.GlobalMaxPooling2D(keepdims=True)(x)))
    x = L.Multiply()([x, L.Activation('sigmoid')(L.Add()([a, m]))])
    s = L.Concatenate()([L.Lambda(lambda t: tf.reduce_mean(t, -1, keepdims=True))(x),
                         L.Lambda(lambda t: tf.reduce_max(t, -1, keepdims=True))(x)])
    return L.Multiply(name='attn_out')([x, L.Conv2D(1, 7, padding='same', activation='sigmoid')(s)])


def build(backbone='densenet121', head='orig', attn=None, n_classes=4, weights='imagenet'):
    ctor, prep = REG[backbone]
    base = ctor(include_top=False, weights=weights, input_shape=(224, 224, 3))
    base._name = 'backbone'
    base.trainable = False
    inp = L.Input((224, 224, 1))
    x = L.Concatenate()([inp, inp, inp])
    x = L.Lambda(prep, name='preprocess')(x)
    x = base(x, training=False)
    if attn:
        x = {'se': se, 'cbam': cbam}[attn](x)
    if head == 'orig':          # head of the original XDS-Net manuscript
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dropout(.30)(L.BatchNormalization()(x))
        x = L.Dense(512, activation='relu')(x)
        x = L.Dropout(.45)(L.BatchNormalization()(x))
    elif head == 'compact':     # avg+max pooling, one regularised 128-unit layer, LayerNorm
        x = L.Concatenate()([L.GlobalAveragePooling2D()(x), L.GlobalMaxPooling2D()(x)])
        x = L.Dropout(.40)(L.LayerNormalization()(x))
        x = L.Dense(128, activation='gelu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
        x = L.Dropout(.50)(x)
    return tf.keras.Model(inp, L.Dense(n_classes, name='logits')(x), name=f'{backbone}_{head}_{attn}')


def set_finetune(model, n_last):
    """n_last: number of deepest backbone layers to unfreeze (0 frozen, -1 all). BN layers in
    the backbone always run in inference mode because it is called with training=False."""
    base = model.get_layer('backbone')
    base.trainable = n_last != 0
    if n_last > 0:
        for layer in base.layers[:-n_last]:
            layer.trainable = False
