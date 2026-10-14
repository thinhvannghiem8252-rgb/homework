"""
MNIST Data Loader for Assignment 2.
Supports loading standard IDX format MNIST files, both gzipped (.gz) and uncompressed.
"""

import os
import gzip
import struct
import numpy as np


def _read_idx_images(filepath: str) -> np.ndarray:
    """Reads MNIST images from an IDX3 file (gzipped or uncompressed)."""
    open_fn = gzip.open if filepath.endswith(".gz") else open
    with open_fn(filepath, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in image file {filepath}, expected 2051")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape((num_images, rows, cols))
        return data


def _read_idx_labels(filepath: str) -> np.ndarray:
    """Reads MNIST labels from an IDX1 file (gzipped or uncompressed)."""
    open_fn = gzip.open if filepath.endswith(".gz") else open
    with open_fn(filepath, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} in label file {filepath}, expected 2049")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels


def _find_file(directory: str, base_name: str) -> str:
    """Finds either the .gz version or the uncompressed version of a file in directory."""
    gz_path = os.path.join(directory, f"{base_name}.gz")
    raw_path = os.path.join(directory, base_name)
    if os.path.exists(gz_path):
        return gz_path
    if os.path.exists(raw_path):
        return raw_path
    raise FileNotFoundError(
        f"Could not find {base_name} or {base_name}.gz in directory: {directory}"
    )


def load_mnist(data_dir: str = "assignment2-data/mnist"):
    """
    Loads MNIST training and test datasets.
    
    :param data_dir: Directory containing MNIST files.
    :return: (X_train, y_train, X_test, y_test)
             X_train: shape (60000, 28, 28), dtype uint8 (0-255)
             y_train: shape (60000,), dtype uint8 (0-9)
             X_test:  shape (10000, 28, 28), dtype uint8 (0-255)
             y_test:  shape (10000,), dtype uint8 (0-9)
    """
    train_images_path = _find_file(data_dir, "train-images-idx3-ubyte")
    train_labels_path = _find_file(data_dir, "train-labels-idx1-ubyte")
    test_images_path = _find_file(data_dir, "t10k-images-idx3-ubyte")
    test_labels_path = _find_file(data_dir, "t10k-labels-idx1-ubyte")

    X_train = _read_idx_images(train_images_path)
    y_train = _read_idx_labels(train_labels_path)
    X_test = _read_idx_images(test_images_path)
    y_test = _read_idx_labels(test_labels_path)

    return X_train, y_train, X_test, y_test


def create_synthetic_mnist(num_train: int = 1000, num_test: int = 200, random_state: int = 42):
    """
    Generates synthetic digit-like 28x28 images for quick verification and smoke testing.
    """
    rng = np.random.RandomState(random_state)
    
    def _draw_digits(n_samples):
        X = np.zeros((n_samples, 28, 28), dtype=np.uint8)
        y = rng.randint(0, 10, size=n_samples).astype(np.uint8)
        for i in range(n_samples):
            digit = y[i]
            # Draw coarse digit features
            if digit == 0:
                # Loop around border
                X[i, 6:22, 6:22] = rng.randint(180, 255)
                X[i, 10:18, 10:18] = 0
            elif digit == 1:
                # Vertical stroke
                col = rng.randint(13, 16)
                X[i, 4:24, col-1:col+2] = rng.randint(200, 255)
            elif digit == 2:
                # Top bar, diagonal, bottom bar
                X[i, 5:8, 7:21] = rng.randint(180, 255)
                X[i, 13:16, 7:21] = rng.randint(180, 255)
                X[i, 21:24, 7:21] = rng.randint(180, 255)
            elif digit == 3:
                X[i, 5:8, 8:21] = rng.randint(180, 255)
                X[i, 13:16, 10:21] = rng.randint(180, 255)
                X[i, 21:24, 8:21] = rng.randint(180, 255)
                X[i, 6:23, 18:21] = rng.randint(180, 255)
            elif digit == 4:
                X[i, 5:16, 8:11] = rng.randint(180, 255)
                X[i, 14:17, 8:22] = rng.randint(180, 255)
                X[i, 5:24, 17:20] = rng.randint(180, 255)
            elif digit == 6:
                X[i, 5:23, 7:10] = rng.randint(180, 255)
                X[i, 13:23, 7:21] = rng.randint(180, 255)
                X[i, 16:20, 10:18] = 0
            elif digit == 7:
                X[i, 5:8, 7:22] = rng.randint(180, 255)
                X[i, 8:24, 17:20] = rng.randint(180, 255)
            elif digit == 8:
                # Two loops
                X[i, 5:23, 7:21] = rng.randint(180, 255)
                X[i, 8:12, 10:18] = 0
                X[i, 16:20, 10:18] = 0
            elif digit == 9:
                X[i, 5:15, 7:21] = rng.randint(180, 255)
                X[i, 8:12, 10:18] = 0
                X[i, 5:24, 18:21] = rng.randint(180, 255)
            else:
                X[i, 5:23, 7:21] = rng.randint(150, 255)
            # Add light Gaussian/random noise
            noise = rng.randint(0, 30, (28, 28), dtype=np.uint8)
            X[i] = np.clip(X[i].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return X, y

    X_train, y_train = _draw_digits(num_train)
    X_test, y_test = _draw_digits(num_test)
    return X_train, y_train, X_test, y_test
