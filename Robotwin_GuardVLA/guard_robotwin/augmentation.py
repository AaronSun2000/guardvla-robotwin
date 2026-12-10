"""Original LIBERO dlimp augmentation recipe, before watermark injection."""
def augment(batch, seed):
    import dlimp as dl
    import tensorflow as tf
    recipe = dict(random_resized_crop=dict(scale=[.9, .9], ratio=[1., 1.]),
                  random_brightness=[.2], random_contrast=[.8, 1.2],
                  random_saturation=[.8, 1.2], random_hue=[.05],
                  augment_order=['random_resized_crop', 'random_brightness', 'random_contrast',
                                 'random_saturation', 'random_hue'])
    for i, key in enumerate(('image_primary', 'image_left_wrist', 'image_right_wrist')):
        image = tf.convert_to_tensor(batch['observation'][key][0])
        batch['observation'][key] = dl.transforms.augment_image(
            image, seed=tf.constant([seed % (2**30), i], tf.int32), **recipe).numpy()[None]
    return batch
